from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from pathlib import Path

from app.eval.metrics import ConfusionMatrix, VariantMetricsSummary

RESULTS_HEADERS = [
    "variant",
    "split",
    "samples",
    "doc_type_acc",
    "doc_type_macro_f1",
    "field_macro_f1",
    "journal_acc",
    "auto_post_rate",
    "auto_post_error_rate",
    "zero_correction_share",
    "mean_tokens",
    "mean_cost_usd",
    "mean_latency_ms",
]


def _summary_row(s: VariantMetricsSummary) -> list[str]:
    return [
        s.variant,
        s.split,
        str(s.sample_count),
        f"{s.doc_type_accuracy:.4f}",
        f"{s.doc_type_macro_f1:.4f}",
        f"{s.field_macro_f1:.4f}",
        f"{s.journal_entry_accuracy:.4f}",
        f"{s.auto_post_rate:.4f}",
        f"{s.auto_post_error_rate:.4f}",
        f"{s.zero_correction_share:.4f}",
        f"{s.mean_tokens_total:.1f}",
        f"{s.mean_cost_usd:.5f}",
        f"{s.mean_latency_ms:.1f}",
    ]


def export_results_csv(
    summaries: Sequence[VariantMetricsSummary],
    output_path: Path | None = None,
) -> str:
    """Format variant comparison metrics as CSV (and optionally write to disk)."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(RESULTS_HEADERS)
    for summary in summaries:
        writer.writerow(_summary_row(summary))
    text = buf.getvalue()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
    return text


def export_results_markdown(
    summaries: Sequence[VariantMetricsSummary],
    output_path: Path | None = None,
) -> str:
    """Format variant comparison metrics as a Markdown table."""
    lines = [
        "| " + " | ".join(RESULTS_HEADERS) + " |",
        "| " + " | ".join(["---"] * len(RESULTS_HEADERS)) + " |",
    ]
    for summary in summaries:
        lines.append("| " + " | ".join(_summary_row(summary)) + " |")
    text = "\n".join(lines) + "\n"
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
    return text


def export_confusion_matrix_csv(
    cm: ConfusionMatrix,
    output_path: Path | None = None,
) -> str:
    """Export classifier confusion matrix (rows=true, cols=predicted) as CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["true\\pred", *cm.labels])
    for lbl, row in zip(cm.labels, cm.matrix):
        writer.writerow([lbl, *(str(v) for v in row)])
    text = buf.getvalue()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
    return text


def export_confusion_matrix_markdown(
    cm: ConfusionMatrix,
    output_path: Path | None = None,
) -> str:
    """Export classifier confusion matrix (rows=true, cols=predicted) as Markdown."""
    headers = ["true \\ pred", *cm.labels]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for lbl, row in zip(cm.labels, cm.matrix):
        lines.append("| " + " | ".join([lbl, *(str(v) for v in row)]) + " |")
    text = "\n".join(lines) + "\n"
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
    return text
