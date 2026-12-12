from __future__ import annotations

import csv
import hashlib
import io
import tempfile
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.agents.graph import run_pipeline
from app.db.seed import seed_chart_of_accounts
from app.eval.metrics import evaluate_single_sample
from app.models.entities import (
    Account,
    Document,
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


@dataclass(frozen=True)
class LearningCurvePoint:
    step: int
    docs_seen_in_memory: int
    sample_id: str
    sample_name: str
    needed_correction: bool
    corrections_needed: int
    journal_correct: bool
    cumulative_correction_rate: float


@dataclass(frozen=True)
class LearningCurveResult:
    points: list[LearningCurvePoint]
    csv_text: str
    markdown_text: str
    svg_text: str


def _resolve_gt_debit_credit_accounts(
    gt: dict[str, Any],
    accounts_by_code: dict[str, Account],
    accounts_by_name: dict[str, Account],
) -> tuple[uuid.UUID, uuid.UUID] | None:
    debit_id: uuid.UUID | None = None
    credit_id: uuid.UUID | None = None
    max_debit = Decimal("0.00")
    max_credit = Decimal("0.00")

    for ln in gt.get("journal_lines") or []:
        code = str(ln.get("account_code") or "").strip()
        name = str(ln.get("account_name") or "").strip()
        acc = accounts_by_code.get(code) or accounts_by_name.get(name)
        if acc is None:
            continue
        deb = to_decimal(ln.get("debit")) or Decimal("0.00")
        cred = to_decimal(ln.get("credit")) or Decimal("0.00")
        if deb > max_debit:
            max_debit = deb
            debit_id = acc.id
        if cred > max_credit:
            max_credit = cred
            credit_id = acc.id

    if debit_id and credit_id:
        return debit_id, credit_id
    return None


def _render_learning_curve_svg(points: Sequence[LearningCurvePoint]) -> str:
    width, height = 640, 320
    pad_l, pad_r, pad_t, pad_b = 60, 24, 28, 48
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    if not points:
        return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"></svg>'

    n = len(points)
    coords: list[tuple[float, float]] = []
    for idx, pt in enumerate(points):
        x = pad_l + (plot_w * idx / max(1, n - 1))
        y = pad_t + plot_h * (1.0 - pt.cumulative_correction_rate)
        coords.append((x, y))

    polyline = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
    circles = "\n".join(
        f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#0f172a" />'
        for x, y in coords
    )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="{width}" height="{height}" fill="#ffffff"/>
  <text x="{width / 2:.0f}" y="18" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="bold" fill="#0f172a">Memory Learning Curve: Cumulative Correction Rate vs Documents Seen</text>
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#94a3b8" stroke-width="1"/>
  <line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#94a3b8" stroke-width="1"/>
  <text x="{pad_l - 8}" y="{pad_t + 4}" text-anchor="end" font-family="sans-serif" font-size="10" fill="#475569">1.0</text>
  <text x="{pad_l - 8}" y="{pad_t + plot_h}" text-anchor="end" font-family="sans-serif" font-size="10" fill="#475569">0.0</text>
  <text x="{pad_l + plot_w / 2:.0f}" y="{height - 12}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#334155">Documents Seen in Memory (0 to {max(0, n - 1)})</text>
  <polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="{polyline}"/>
{circles}
</svg>
"""


def run_memory_learning_curve(
    db: Session,
    samples: Sequence[EvalSample],
    *,
    llm: GroqLLMService | None = None,
    ocr_provider: OCRProvider | None = None,
    embedder: EmbeddingService | None = None,
    output_dir: Path | None = None,
) -> LearningCurveResult:
    """Evaluate samples sequentially, adding simulated corrections to memory only AFTER evaluation."""
    if not samples:
        raise ValueError("At least one sample is required for learning curve evaluation")

    org = Organization(name=f"Eval Learning Curve {uuid.uuid4()}")
    db.add(org)
    db.flush()
    accounts_by_name = seed_chart_of_accounts(db, org.id)
    accounts_by_code = {acc.code: acc for acc in accounts_by_name.values()}
    code_by_name = {acc.name: acc.code for acc in accounts_by_name.values()}

    emb_svc = embedder or get_embedding_service()
    seen_sample_ids: set[uuid.UUID] = set()
    seen_shas: set[str] = set()
    points: list[LearningCurvePoint] = []
    correction_docs_so_far = 0

    try:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_root = Path(tmp_str)
            for idx, sample in enumerate(samples, start=1):
                src_path = Path(sample.file_path)
                raw_bytes = src_path.read_bytes()
                sha = hashlib.sha256(raw_bytes).hexdigest()

                # Strict no-leakage invariant
                if sample.id in seen_sample_ids or sha in seen_shas:
                    raise RuntimeError(
                        f"Leakage detected: sample {sample.name!r} is already in memory before evaluation!"
                    )

                sample_dir = tmp_root / f"step_{idx}"
                sample_dir.mkdir(parents=True, exist_ok=True)
                local_src = sample_dir / src_path.name
                local_src.write_bytes(raw_bytes)
                preprocess_document(local_src, output_dir=sample_dir / "pages", include_ocr_variant=True)

                doc = Document(
                    org_id=org.id,
                    file_path=str(local_src),
                    original_filename=src_path.name,
                    sha256=sha,
                    status=DocStatus.UPLOADED,
                )
                db.add(doc)
                db.flush()

                state = run_pipeline(
                    doc.id,
                    config={
                        "use_ocr_crosscheck": True,
                        "use_validators": True,
                        "use_memory": True,
                        "use_confidence_gate": True,
                    },
                    db=db,
                    llm=llm,
                    ocr_provider=ocr_provider or RapidOCRProvider(),
                    embedder=emb_svc,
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
                    code_by_name=code_by_name,
                )
                needed_corr = not outcome.zero_corrections
                if needed_corr:
                    correction_docs_so_far += 1

                points.append(
                    LearningCurvePoint(
                        step=idx,
                        docs_seen_in_memory=idx - 1,
                        sample_id=str(sample.id),
                        sample_name=sample.name,
                        needed_correction=needed_corr,
                        corrections_needed=outcome.corrections_needed,
                        journal_correct=outcome.journal_correct,
                        cumulative_correction_rate=correction_docs_so_far / idx,
                    )
                )

                # Apply simulated human correction AFTER evaluation
                pair = _resolve_gt_debit_credit_accounts(
                    sample.ground_truth, accounts_by_code, accounts_by_name
                )
                if pair is not None:
                    gt_fields = sample.ground_truth.get("fields") or {}
                    cp = gt_fields.get("vendor_name") or gt_fields.get("payee_name")
                    desc = gt_fields.get("description") or gt_fields.get("invoice_number") or sample.name
                    amt = to_decimal(
                        gt_fields.get("total_amount") or gt_fields.get("amount_in_figures")
                    )
                    add_example(
                        db,
                        org.id,
                        counterparty=str(cp) if cp else None,
                        description=str(desc) if desc else None,
                        direction=TxnDirection.SENT,
                        debit_account_id=pair[0],
                        credit_account_id=pair[1],
                        amount=amt,
                        embedder=emb_svc,
                    )
                seen_sample_ids.add(sample.id)
                seen_shas.add(sha)
    finally:
        if db.is_active:
            db.execute(delete(MemoryExample).where(MemoryExample.org_id == org.id))
            db.execute(delete(Transaction).where(Transaction.org_id == org.id))
            db.execute(delete(Document).where(Document.org_id == org.id))
            db.execute(delete(Account).where(Account.org_id == org.id))
            db.execute(delete(Organization).where(Organization.id == org.id))
            db.flush()

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "step",
            "docs_seen_in_memory",
            "sample_name",
            "needed_correction",
            "corrections_needed",
            "journal_correct",
            "cumulative_correction_rate",
        ]
    )
    for pt in points:
        writer.writerow(
            [
                pt.step,
                pt.docs_seen_in_memory,
                pt.sample_name,
                str(pt.needed_correction).lower(),
                pt.corrections_needed,
                str(pt.journal_correct).lower(),
                f"{pt.cumulative_correction_rate:.4f}",
            ]
        )
    csv_text = buf.getvalue()

    md_lines = [
        "| step | docs_seen | sample | needed_correction | corrections_needed | journal_correct | cumulative_correction_rate |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for pt in points:
        md_lines.append(
            f"| {pt.step} | {pt.docs_seen_in_memory} | {pt.sample_name} | "
            f"{pt.needed_correction} | {pt.corrections_needed} | {pt.journal_correct} | "
            f"{pt.cumulative_correction_rate:.4f} |"
        )
    markdown_text = "\n".join(md_lines) + "\n"
    svg_text = _render_learning_curve_svg(points)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "learning_curve.csv").write_text(csv_text, encoding="utf-8")
        (output_dir / "learning_curve.md").write_text(markdown_text, encoding="utf-8")
        (output_dir / "learning_curve.svg").write_text(svg_text, encoding="utf-8")

    return LearningCurveResult(
        points=points,
        csv_text=csv_text,
        markdown_text=markdown_text,
        svg_text=svg_text,
    )
