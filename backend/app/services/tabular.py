from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import pandas as pd

from app.models.enums import DocType, TxnDirection
from app.prompts import load_prompt
from app.schemas.extraction import (
    BankStatement,
    BankStatementRow,
    ColumnMapping,
    ExpenseList,
    ExpenseListRow,
)
from app.services.llm import GroqLLMService
from app.validators.types import parse_date_value

TABULAR_EXTENSIONS = {".csv", ".xlsx"}


class TabularParseError(ValueError):
    """Raised when a CSV or XLSX file cannot be parsed into valid rows."""


def _clean_decimal_str(raw: Any) -> Decimal | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.lower() in ("nan", "none", "null", "-", "--"):
        return None
    cleaned = (
        text.replace("₹", "")
        .replace("INR", "")
        .replace("Rs.", "")
        .replace("Rs", "")
        .replace(",", "")
        .strip()
    )
    if not cleaned:
        return None
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def _clean_direction(raw: Any, default_dir: TxnDirection) -> TxnDirection:
    if raw is None:
        return default_dir
    low = str(raw).strip().lower()
    if low in ("received", "credit", "cr", "in", "inflow", "income", "deposit"):
        return TxnDirection.RECEIVED
    if low in ("sent", "debit", "dr", "out", "outflow", "expense", "withdrawal", "paid"):
        return TxnDirection.SENT
    return default_dir


def read_tabular_dataframe(file_path: Path) -> pd.DataFrame:
    """Load a CSV or XLSX file into a pandas DataFrame with string cell values."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            df = pd.read_csv(path, dtype=str, keep_default_na=False)
        elif suffix == ".xlsx":
            df = pd.read_excel(path, dtype=str, keep_default_na=False, engine="openpyxl")
        else:
            raise TabularParseError(f"Unsupported tabular extension: {suffix}")
    except TabularParseError:
        raise
    except Exception as exc:
        raise TabularParseError(f"Failed to parse {path.name}: {exc}") from exc

    df.columns = [str(col).strip() for col in df.columns]
    df = df.dropna(how="all")
    if df.empty or len(df.columns) < 2:
        raise TabularParseError(f"Spreadsheet {path.name} has no usable rows or columns.")
    return df


def infer_column_mapping(
    df: pd.DataFrame,
    file_sha256: str,
    *,
    llm: GroqLLMService | None = None,
) -> tuple[ColumnMapping, int, int, int, str]:
    """Use the Groq TEXT model once to map spreadsheet column names to schema fields."""
    columns = list(df.columns)
    sample_rows = df.head(5).to_dict(orient="records")
    prompt_tpl, prompt_version = load_prompt("map_columns_v1")
    prompt = prompt_tpl.replace(
        "{columns_json}", json.dumps(columns, indent=2)
    ).replace(
        "{sample_rows_json}", json.dumps(sample_rows, indent=2)
    )

    service = llm or GroqLLMService()
    res = service.call_json(
        prompt=prompt,
        prompt_version=prompt_version,
        schema=ColumnMapping,
        file_sha256=f"tabular:{file_sha256}",
        image_paths=None,
    )
    return res.parsed, res.tokens_in, res.tokens_out, res.latency_ms, res.model_name


def parse_tabular_rows(
    df: pd.DataFrame,
    mapping: ColumnMapping,
) -> tuple[DocType, dict[str, Any]]:
    """Transform all DataFrame rows into normalized BankStatement or ExpenseList fields."""
    cols = set(df.columns)
    if mapping.date_column not in cols:
        raise TabularParseError(f"Mapped date column {mapping.date_column!r} not in {sorted(cols)}")
    if mapping.description_column not in cols:
        raise TabularParseError(
            f"Mapped description column {mapping.description_column!r} not in {sorted(cols)}"
        )

    is_statement = mapping.doc_type == "bank_statement" or (
        mapping.debit_column in cols and mapping.credit_column in cols
    )

    if is_statement:
        stmt_rows: list[BankStatementRow] = []
        for _, row in df.iterrows():
            dt = parse_date_value(row.get(mapping.date_column))
            desc = str(row.get(mapping.description_column) or "").strip() or None
            deb = _clean_decimal_str(row.get(mapping.debit_column)) if mapping.debit_column in cols else None
            cred = _clean_decimal_str(row.get(mapping.credit_column)) if mapping.credit_column in cols else None
            bal = _clean_decimal_str(row.get(mapping.balance_column)) if mapping.balance_column in cols else None

            if (deb is None or deb == 0) and (cred is None or cred == 0):
                if mapping.amount_column in cols:
                    amt = _clean_decimal_str(row.get(mapping.amount_column))
                    if amt is not None and amt > 0:
                        row_dir = (
                            _clean_direction(row.get(mapping.direction_column), mapping.default_direction)
                            if mapping.direction_column in cols
                            else mapping.default_direction
                        )
                        if row_dir == TxnDirection.RECEIVED:
                            cred = amt
                        else:
                            deb = amt
                if (deb is None or deb == 0) and (cred is None or cred == 0):
                    continue

            stmt_rows.append(
                BankStatementRow(
                    date=dt,
                    description=desc,
                    debit=deb,
                    credit=cred,
                    balance=bal,
                )
            )

        if not stmt_rows:
            raise TabularParseError("No valid transaction rows parsed from statement spreadsheet.")
        dates = [r.date for r in stmt_rows if r.date is not None]
        model = BankStatement(
            period_start=min(dates) if dates else None,
            period_end=max(dates) if dates else None,
            rows=stmt_rows,
            uncertain_fields=list(mapping.uncertain_fields),
        )
        return DocType.BANK_STATEMENT, model.model_dump(mode="json")

    exp_rows: list[ExpenseListRow] = []
    for _, row in df.iterrows():
        dt = parse_date_value(row.get(mapping.date_column))
        desc = str(row.get(mapping.description_column) or "").strip() or None
        amt = _clean_decimal_str(row.get(mapping.amount_column)) if mapping.amount_column in cols else None
        row_dir = (
            _clean_direction(row.get(mapping.direction_column), mapping.default_direction)
            if mapping.direction_column in cols
            else mapping.default_direction
        )
        if amt is None and mapping.debit_column in cols and mapping.credit_column in cols:
            deb = _clean_decimal_str(row.get(mapping.debit_column))
            cred = _clean_decimal_str(row.get(mapping.credit_column))
            if deb and deb > 0:
                amt = deb
                row_dir = TxnDirection.SENT
            elif cred and cred > 0:
                amt = cred
                row_dir = TxnDirection.RECEIVED

        if amt is None or amt <= Decimal("0.00"):
            continue

        exp_rows.append(
            ExpenseListRow(
                date=dt,
                description=desc,
                amount=abs(amt),
                direction=row_dir,
            )
        )

    if not exp_rows:
        raise TabularParseError("No valid rows parsed from expense/income spreadsheet.")

    exp_model = ExpenseList(
        rows=exp_rows,
        uncertain_fields=list(mapping.uncertain_fields),
    )
    return DocType.EXPENSE_LIST, exp_model.model_dump(mode="json")
