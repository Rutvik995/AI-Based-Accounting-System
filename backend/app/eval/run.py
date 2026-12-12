from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import uuid
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.agents.graph import run_pipeline
from app.core.config import settings
from app.db.seed import seed_chart_of_accounts
from app.db.session import SessionLocal
from app.eval.classical import run_classical_baseline
from app.eval.learning_curve import _resolve_gt_debit_credit_accounts, run_memory_learning_curve
from app.eval.metrics import (
    SampleEvalOutcome,
    VariantMetricsSummary,
    compute_variant_metrics,
    estimate_cost_usd,
    evaluate_single_sample,
)
from app.eval.report import (
    export_confusion_matrix_csv,
    export_confusion_matrix_markdown,
    export_results_csv,
    export_results_markdown,
)
from app.eval.single_shot import run_baseline_single_shot
from app.models.entities import (
    Account,
    AgentEvent,
    Document,
    EvalResult,
    EvalRun,
    EvalSample,
    MemoryExample,
    Organization,
    Transaction,
)
from app.models.enums import DocStatus, TxnDirection
from app.services.embeddings import EmbeddingService, get_embedding_service
from app.services.llm import GroqLLMService
from app.services.memory import add_example
from app.services.ocr import OCRProvider, RapidOCRProvider
from app.services.preprocess import preprocess_document
from app.validators.types import to_decimal

VARIANT_CONFIGS: dict[str, dict[str, Any]] = {
    "baseline_single_shot": {
        "mode": "single_shot",
        "use_ocr_crosscheck": False,
        "use_validators": False,
        "use_memory": False,
        "use_confidence_gate": False,
    },
    "vlm_validators": {
        "mode": "graph",
        "use_ocr_crosscheck": False,
        "use_validators": True,
        "use_memory": False,
        "use_confidence_gate": True,
    },
    "vlm_validators_ocr": {
        "mode": "graph",
        "use_ocr_crosscheck": True,
        "use_validators": True,
        "use_memory": False,
        "use_confidence_gate": True,
    },
    "full_agent": {
        "mode": "graph",
        "use_ocr_crosscheck": True,
        "use_validators": True,
        "use_memory": True,
        "use_confidence_gate": True,
    },
    "classical": {
        "mode": "classical",
        "use_ocr_crosscheck": True,
        "use_validators": False,
        "use_memory": False,
        "use_confidence_gate": False,
    },
}


def _seed_memory_from_dev_only(
    db: Session,
    org_id: uuid.UUID,
    dev_samples: Sequence[EvalSample],
    accounts_by_code: dict[str, Account],
    accounts_by_name: dict[str, Account],
    embedder: EmbeddingService,
) -> tuple[set[uuid.UUID], set[str]]:
    """Populate memory_examples strictly from dev split samples (never test)."""
    memory_ids: set[uuid.UUID] = set()
    memory_shas: set[str] = set()

    for sample in dev_samples:
        if sample.split != "dev":
            raise RuntimeError("Memory seeding attempted with non-dev sample!")
        pair = _resolve_gt_debit_credit_accounts(
            sample.ground_truth, accounts_by_code, accounts_by_name
        )
        if pair is None:
            continue
        src = Path(sample.file_path)
        if src.exists():
            memory_shas.add(hashlib.sha256(src.read_bytes()).hexdigest())
        memory_ids.add(sample.id)

        gt_fields = sample.ground_truth.get("fields") or {}
        cp = gt_fields.get("vendor_name") or gt_fields.get("payee_name")
        desc = gt_fields.get("description") or gt_fields.get("invoice_number") or sample.name
        amt = to_decimal(
            gt_fields.get("total_amount") or gt_fields.get("amount_in_figures")
        )
        add_example(
            db,
            org_id,
            counterparty=str(cp) if cp else None,
            description=str(desc) if desc else None,
            direction=TxnDirection.SENT,
            debit_account_id=pair[0],
            credit_account_id=pair[1],
            amount=amt,
            embedder=embedder,
        )
    return memory_ids, memory_shas


def evaluate_variant(
    db: Session,
    *,
    variant: str,
    split: str = "test",
    llm: GroqLLMService | None = None,
    ocr_provider: OCRProvider | None = None,
    embedder: EmbeddingService | None = None,
) -> tuple[EvalRun, VariantMetricsSummary]:
    """Run an evaluation variant over eval_samples for ``split`` and persist eval_runs/eval_results."""
    if variant not in VARIANT_CONFIGS:
        raise ValueError(
            f"Unknown variant {variant!r}. Choose from: {', '.join(VARIANT_CONFIGS)}"
        )
    if split not in ("dev", "test"):
        raise ValueError(f"split must be 'dev' or 'test', got {split!r}")

    samples = db.scalars(
        select(EvalSample)
        .where(EvalSample.split == split)
        .order_by(EvalSample.name.asc())
    ).all()
    if not samples:
        raise ValueError(f"No eval_samples found for split={split!r}")

    variant_cfg = dict(VARIANT_CONFIGS[variant])
    run_record = EvalRun(
        name=f"{variant}:{split}",
        config={
            **variant_cfg,
            "variant": variant,
            "split": split,
            "vision_model": settings.GROQ_VISION_MODEL,
            "text_model": settings.GROQ_TEXT_MODEL,
        },
    )
    db.add(run_record)
    db.flush()

    eval_org = Organization(name=f"Eval {variant} {uuid.uuid4()}")
    db.add(eval_org)
    db.flush()

    accounts_by_name = seed_chart_of_accounts(db, eval_org.id)
    accounts = list(accounts_by_name.values())
    accounts_by_code = {acc.code: acc for acc in accounts}
    code_by_name = {acc.name: acc.code for acc in accounts}

    emb_svc = embedder or get_embedding_service()
    ocr_svc = ocr_provider or RapidOCRProvider()
    llm_svc = llm or GroqLLMService()

    memory_sample_ids: set[uuid.UUID] = set()
    memory_shas: set[str] = set()

    if variant == "full_agent" and split == "test":
        dev_samples = db.scalars(
            select(EvalSample)
            .where(EvalSample.split == "dev")
            .order_by(EvalSample.name.asc())
        ).all()
        memory_sample_ids, memory_shas = _seed_memory_from_dev_only(
            db, eval_org.id, dev_samples, accounts_by_code, accounts_by_name, emb_svc
        )

    outcomes: list[SampleEvalOutcome] = []

    try:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_root = Path(tmp_str)
            for idx, sample in enumerate(samples, start=1):
                src_path = Path(sample.file_path)
                if not src_path.exists():
                    raise FileNotFoundError(f"Eval sample file missing: {src_path}")

                raw_bytes = src_path.read_bytes()
                sha = hashlib.sha256(raw_bytes).hexdigest()

                # Never evaluate on documents that were added to memory
                if sample.id in memory_sample_ids or sha in memory_shas:
                    raise RuntimeError(
                        f"Evaluation leakage detected: sample {sample.name!r} is in memory!"
                    )

                sample_dir = tmp_root / f"sample_{idx}"
                sample_dir.mkdir(parents=True, exist_ok=True)
                local_src = sample_dir / src_path.name
                local_src.write_bytes(raw_bytes)
                prep = preprocess_document(
                    local_src,
                    output_dir=sample_dir / "pages",
                    include_ocr_variant=variant_cfg["use_ocr_crosscheck"] or variant == "classical",
                )

                tokens_in = 0
                tokens_out = 0
                latency_ms = 0
                cost_usd = Decimal("0.00000")

                if variant == "baseline_single_shot":
                    pred_raw = run_baseline_single_shot(
                        prep.page_paths, sha, accounts, llm=llm_svc
                    )
                    tokens_in = int(pred_raw.get("tokens_in") or 0)
                    tokens_out = int(pred_raw.get("tokens_out") or 0)
                    latency_ms = int(pred_raw.get("latency_ms") or 0)
                    cost_usd = estimate_cost_usd(
                        pred_raw.get("model_name"), tokens_in, tokens_out
                    )
                    predicted = {
                        "doc_type": pred_raw["doc_type"],
                        "fields": pred_raw["fields"],
                        "journal_lines": pred_raw["journal_lines"],
                        "decision": pred_raw["decision"],
                    }

                elif variant == "classical":
                    ocr_inputs = prep.ocr_page_paths or prep.page_paths
                    pred_raw = run_classical_baseline(
                        ocr_inputs, accounts, ocr_provider=ocr_svc
                    )
                    latency_ms = int(pred_raw.get("latency_ms") or 0)
                    predicted = {
                        "doc_type": pred_raw["doc_type"],
                        "fields": pred_raw["fields"],
                        "journal_lines": pred_raw["journal_lines"],
                        "decision": pred_raw["decision"],
                    }

                else:
                    doc = Document(
                        org_id=eval_org.id,
                        file_path=str(local_src),
                        original_filename=src_path.name,
                        sha256=sha,
                        page_count=prep.page_count,
                        status=DocStatus.UPLOADED,
                    )
                    db.add(doc)
                    db.flush()

                    state = run_pipeline(
                        doc.id,
                        config={
                            "use_ocr_crosscheck": variant_cfg["use_ocr_crosscheck"],
                            "use_validators": variant_cfg["use_validators"],
                            "use_memory": variant_cfg["use_memory"],
                            "use_confidence_gate": variant_cfg["use_confidence_gate"],
                        },
                        db=db,
                        llm=llm_svc,
                        ocr_provider=ocr_svc,
                        embedder=emb_svc,
                    )

                    events = db.scalars(
                        select(AgentEvent).where(AgentEvent.document_id == doc.id)
                    ).all()
                    tokens_in = sum(int(e.tokens_in or 0) for e in events)
                    tokens_out = sum(int(e.tokens_out or 0) for e in events)
                    latency_ms = sum(int(e.duration_ms or 0) for e in events)
                    cost_usd = estimate_cost_usd(
                        state.get("extraction", {}).get("model_name") or settings.GROQ_VISION_MODEL,
                        tokens_in,
                        tokens_out,
                    )

                    pred_lines = [
                        {
                            "account_code": ln.get("account_code"),
                            "account_name": ln.get("account_name"),
                            "debit": ln.get("debit"),
                            "credit": ln.get("credit"),
                        }
                        for ln in state.get("mapping", {}).get("lines", [])
                    ]
                    predicted = {
                        "doc_type": state.get("doc_type", "unknown"),
                        "fields": state.get("extraction", {}).get("fields", {}),
                        "journal_lines": pred_lines,
                        "decision": state.get("decision", "needs_review"),
                    }

                outcome = evaluate_single_sample(
                    sample_id=str(sample.id),
                    sample_name=sample.name,
                    ground_truth=sample.ground_truth,
                    predicted=predicted,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    cost_usd=cost_usd,
                    latency_ms=latency_ms,
                    code_by_name=code_by_name,
                )
                outcomes.append(outcome)

                safe_predicted = json.loads(json.dumps(predicted, default=str))
                safe_metrics = json.loads(
                    json.dumps(
                        {
                            "doc_type_correct": outcome.doc_type_correct,
                            "journal_correct": outcome.journal_correct,
                            "zero_corrections": outcome.zero_corrections,
                            "corrections_needed": outcome.corrections_needed,
                            "decision": outcome.decision,
                            "field_matches": outcome.field_matches,
                            "tokens_in": tokens_in,
                            "tokens_out": tokens_out,
                        },
                        default=str,
                    )
                )
                db.add(
                    EvalResult(
                        run_id=run_record.id,
                        sample_id=sample.id,
                        predicted=safe_predicted,
                        metrics=safe_metrics,
                        cost_usd=cost_usd,
                        latency_ms=latency_ms,
                    )
                )
                db.flush()
    finally:
        if db.is_active:
            db.execute(delete(MemoryExample).where(MemoryExample.org_id == eval_org.id))
            db.execute(delete(Transaction).where(Transaction.org_id == eval_org.id))
            db.execute(delete(Document).where(Document.org_id == eval_org.id))
            db.execute(delete(Account).where(Account.org_id == eval_org.id))
            db.execute(delete(Organization).where(Organization.id == eval_org.id))
            db.flush()

    summary = compute_variant_metrics(variant, split, outcomes)
    return run_record, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run research evaluation harness on eval_samples."
    )
    parser.add_argument(
        "--variant",
        choices=[*VARIANT_CONFIGS.keys(), "all"],
        default="full_agent",
        help="Pipeline variant to evaluate (or 'all').",
    )
    parser.add_argument(
        "--split",
        choices=["dev", "test"],
        default="test",
        help="Fixed dataset split to evaluate.",
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help="Optional directory to write CSV/Markdown tables and confusion matrices.",
    )
    parser.add_argument(
        "--learning-curve",
        action="store_true",
        help="Also run sequential memory learning curve on the selected split.",
    )
    args = parser.parse_args()

    variants = list(VARIANT_CONFIGS.keys()) if args.variant == "all" else [args.variant]
    summaries: list[VariantMetricsSummary] = []

    with SessionLocal() as db:
        with db.begin():
            for v in variants:
                run_rec, summary = evaluate_variant(db, variant=v, split=args.split)
                summaries.append(summary)
                print(
                    f"[{v} | {args.split}] run_id={run_rec.id} "
                    f"doc_acc={summary.doc_type_accuracy:.3f} "
                    f"journal_acc={summary.journal_entry_accuracy:.3f} "
                    f"auto_post={summary.auto_post_rate:.3f} "
                    f"auto_err={summary.auto_post_error_rate:.3f}"
                )

            if args.learning_curve:
                samples = db.scalars(
                    select(EvalSample)
                    .where(EvalSample.split == args.split)
                    .order_by(EvalSample.name.asc())
                ).all()
                lc = run_memory_learning_curve(
                    db,
                    samples,
                    output_dir=args.export_dir,
                )
                print(f"Learning curve completed ({len(lc.points)} steps).")

    md_table = export_results_markdown(
        summaries,
        (args.export_dir / f"results_{args.split}.md") if args.export_dir else None,
    )
    export_results_csv(
        summaries,
        (args.export_dir / f"results_{args.split}.csv") if args.export_dir else None,
    )
    if args.export_dir and summaries:
        for s in summaries:
            export_confusion_matrix_csv(
                s.confusion_matrix,
                args.export_dir / f"confusion_{s.variant}_{args.split}.csv",
            )
            export_confusion_matrix_markdown(
                s.confusion_matrix,
                args.export_dir / f"confusion_{s.variant}_{args.split}.md",
            )
    print("\n" + md_table)


if __name__ == "__main__":
    main()
