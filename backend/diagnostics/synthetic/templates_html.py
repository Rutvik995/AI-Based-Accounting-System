from __future__ import annotations

import html
import shutil
import subprocess
import tempfile
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageChops

from app.validators.accounting import compute_gstin_check_digit

INVOICE_RECEIPT_LAYOUTS: tuple[str, ...] = (
    "gst_tax_invoice_classic",
    "gst_interstate_wholesale",
    "gst_modern_minimal",
    "retail_thermal_receipt",
    "cash_memo_handbill",
    "pharmacy_grocery_bill",
)

FONTS_DIR = Path(__file__).resolve().parent / "fonts"

HANDWRITING_FONTS: tuple[tuple[str, str, str], ...] = (
    ("KalamHand", "Kalam-Regular.ttf", "24px"),
    ("CaveatHand", "Caveat.ttf", "28px"),
    ("PatrickHand", "PatrickHand-Regular.ttf", "24px"),
    ("IndieHand", "IndieFlower-Regular.ttf", "24px"),
)


def make_synthetic_gstin(state_code: str, seed_idx: int) -> str:
    """Build a syntactically valid 15-char invented GSTIN using compute_gstin_check_digit."""
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    c1 = letters[(seed_idx * 3 + 1) % len(letters)]
    c2 = letters[(seed_idx * 7 + 2) % len(letters)]
    c3 = letters[(seed_idx * 11 + 5) % len(letters)]
    c4 = "P"
    c5 = letters[(seed_idx * 5 + 9) % len(letters)]
    num4 = f"{1000 + ((seed_idx * 137) % 8999):04d}"
    prefix14 = f"{state_code}{c1}{c2}{c3}{c4}{c5}{num4}{c1}1Z"
    return prefix14 + compute_gstin_check_digit(prefix14)


def _fmt_indian_date(iso_date: str, style: str = "slash") -> str:
    parts = iso_date.split("-")
    if len(parts) != 3:
        return iso_date
    yyyy, mm, dd = parts
    if style == "dash":
        return f"{dd}-{mm}-{yyyy}"
    if style == "short":
        return f"{dd}/{mm}/{yyyy[-2:]}"
    return f"{dd}/{mm}/{yyyy}"


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val))


def _jitter_chars_html(
    text: str,
    rng: np.random.Generator,
    *,
    base_size_px: float = 22.0,
    base_opacity: float = 0.88,
) -> str:
    """Wrap characters in micro-jittered spans (baseline, size, slant, opacity) via seeded RNG."""
    spans: list[str] = []
    for ch in text:
        if ch == " ":
            spans.append("<span style='display:inline-block;width:0.32em;'>&nbsp;</span>")
            continue
        dy = float(rng.uniform(-2.2, 2.2))
        deg = float(rng.uniform(-4.5, 4.5))
        scale = float(rng.uniform(0.92, 1.09))
        opacity = float(np.clip(base_opacity + rng.uniform(-0.14, 0.10), 0.62, 0.99))
        sz = base_size_px * scale
        spans.append(
            "<span style=\"display:inline-block;"
            f"transform:translateY({dy:.2f}px) rotate({deg:.2f}deg);"
            f"font-size:{sz:.1f}px;opacity:{opacity:.2f};\">{html.escape(ch)}</span>"
        )
    return "".join(spans)


def _stamp_over_total_html(doc: dict[str, Any]) -> str:
    if not doc.get("stamp_over_total"):
        return ""
    label = _esc(doc.get("stamp_text") or "VERIFIED PAID")
    return (
        "<div style=\"position:absolute;right:56px;bottom:34px;border:3px double rgba(185,28,28,0.68);"
        "color:rgba(185,28,28,0.72);padding:6px 14px;font-weight:800;font-size:15px;"
        "letter-spacing:1.2px;transform:rotate(-14deg);border-radius:4px;pointer-events:none;\">"
        f"{label}</div>"
    )


def _render_gst_tax_invoice_classic(doc: dict[str, Any]) -> str:
    f = doc["fields"]
    rows_html = "".join(
        f"""
        <tr>
          <td>{idx}</td>
          <td>{_esc(it['description'])}</td>
          <td>{_esc(it.get('hsn_code') or '4901')}</td>
          <td class="num">{_esc(it['quantity'])}</td>
          <td class="num">{_esc(it['unit_price'])}</td>
          <td class="num">{_esc(it['amount'])}</td>
        </tr>"""
        for idx, it in enumerate(f["line_items"], start=1)
    )
    round_off_html = (
        f"<tr><td colspan='5' class='num'>Round Off</td><td class='num'>{_esc(doc.get('round_off'))}</td></tr>"
        if doc.get("round_off") not in (None, "0.00", "0", 0)
        else ""
    )
    stamp = (
        f"<div class='stamp paid'>PAID ({_esc((f.get('payment_method') or 'BANK').upper())})</div>"
        if f["payment_status"] == "paid"
        else f"<div class='stamp unpaid'>PAYMENT DUE BY {_fmt_indian_date(f.get('due_date') or f['invoice_date'])}</div>"
    )
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
      body {{ margin:0; padding:18px; background:#fff; font-family: sans-serif; color:#111; }}
      .sheet {{ width:760px; border:2px solid #222; padding:20px; box-sizing:border-box; position:relative; background:#fff; }}
      .header {{ display:flex; justify-content:space-between; border-bottom:2px solid #222; padding-bottom:10px; }}
      .title {{ font-size:20px; font-weight:700; letter-spacing:1px; }}
      .parties {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; margin:12px 0; font-size:12px; }}
      .box {{ border:1px solid #888; padding:8px; }}
      table {{ width:100%; border-collapse:collapse; margin-top:10px; font-size:12px; }}
      th, td {{ border:1px solid #444; padding:6px 8px; }}
      th {{ background:#eef2f7; text-align:left; }}
      .num {{ text-align:right; font-family: monospace; }}
      .total-row {{ font-weight:700; background:#f8fafc; font-size:13px; }}
      .stamp {{ position:absolute; top:92px; right:32px; border:3px solid; padding:4px 10px; font-weight:700; font-size:13px; transform:rotate(-7deg); opacity:0.85; }}
      .paid {{ color:#15803d; border-color:#15803d; }}
      .unpaid {{ color:#b91c1c; border-color:#b91c1c; }}
    </style></head><body><div class="sheet">
      {stamp}
      {_stamp_over_total_html(doc)}
      <div class="header">
        <div>
          <div style="font-size:18px;font-weight:700;">{_esc(f['vendor_name'])}</div>
          <div style="font-size:11px;color:#444;">{_esc(doc.get('vendor_address'))}</div>
          {f"<div style='font-size:12px;margin-top:4px;'><b>GSTIN:</b> {_esc(f.get('vendor_gstin'))}</div>" if f.get('vendor_gstin') else ""}
        </div>
        <div style="text-align:right;">
          <div class="title">TAX INVOICE</div>
          <div style="font-size:12px;margin-top:4px;"><b>Invoice No:</b> {_esc(f['invoice_number'])}</div>
          <div style="font-size:12px;"><b>Date:</b> {_fmt_indian_date(f['invoice_date'])}</div>
          {f"<div style='font-size:12px;'><b>Due Date:</b> {_fmt_indian_date(f['due_date'])}</div>" if f.get('due_date') else ''}
        </div>
      </div>
      <div class="parties">
        <div class="box"><b>Bill To:</b><br>{_esc(f.get('buyer_name'))}<br>{f"GSTIN: {_esc(f.get('buyer_gstin'))}" if f.get('buyer_gstin') else ""}</div>
        <div class="box"><b>Terms / Mode:</b><br>{_esc('Settled ' + str(f.get('payment_method') or 'NEFT') if f['payment_status']=='paid' else 'Credit - Unpaid (Payable in 15 Days)')}</div>
      </div>
      <table>
        <thead><tr><th>#</th><th>Item Description</th><th>HSN</th><th class="num">Qty</th><th class="num">Rate (INR)</th><th class="num">Amount (INR)</th></tr></thead>
        <tbody>{rows_html}</tbody>
        <tfoot>
          <tr><td colspan="5" class="num">Taxable Subtotal</td><td class="num">{_esc(f['subtotal'])}</td></tr>
          <tr><td colspan="5" class="num">CGST (9%)</td><td class="num">{_esc(f.get('cgst') or '0.00')}</td></tr>
          <tr><td colspan="5" class="num">SGST (9%)</td><td class="num">{_esc(f.get('sgst') or '0.00')}</td></tr>
          {round_off_html}
          <tr class="total-row"><td colspan="5" class="num">Grand Total (INR)</td><td class="num">Rs. {_esc(f['total_amount'])}</td></tr>
        </tfoot>
      </table>
      <div style="margin-top:14px;font-size:11px;display:flex;justify-content:space-between;">
        <span>Subject to local jurisdiction</span><span>Authorised Signatory</span>
      </div>
    </div></body></html>"""


def _render_gst_interstate_wholesale(doc: dict[str, Any]) -> str:
    f = doc["fields"]
    rows_html = "".join(
        f"<tr><td>{_esc(it['description'])}</td><td>{_esc(it.get('hsn_code') or '8471')}</td>"
        f"<td class='num'>{_esc(it['quantity'])}</td><td class='num'>{_esc(it['unit_price'])}</td>"
        f"<td class='num'>{_esc(it['amount'])}</td></tr>"
        for it in f["line_items"]
    )
    round_line = (
        f"<div>Round Off: <b>{_esc(doc.get('round_off'))}</b></div>"
        if doc.get("round_off") not in (None, "0.00", "0", 0)
        else ""
    )
    status_box = (
        f"STATUS: PAID ({_esc((f.get('payment_method') or 'RTGS').upper())})"
        if f["payment_status"] == "paid"
        else f"STATUS: UNPAID / CREDIT (DUE {_fmt_indian_date(f.get('due_date') or f['invoice_date'], 'dash')})"
    )
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
      body {{ margin:0; padding:18px; background:#fff; font-family: sans-serif; color:#1e293b; }}
      .card {{ width:780px; border:1px solid #334155; background:#fff; position:relative; }}
      .top {{ background:#0f172a; color:#fff; padding:14px 18px; display:flex; justify-content:space-between; align-items:center; }}
      .body {{ padding:16px 18px; font-size:12px; }}
      table {{ width:100%; border-collapse:collapse; margin:12px 0; }}
      th {{ border-bottom:2px solid #0f172a; padding:6px; text-align:left; font-size:11px; text-transform:uppercase; }}
      td {{ border-bottom:1px solid #cbd5e1; padding:7px 6px; }}
      .num {{ text-align:right; font-variant-numeric: tabular-nums; }}
      .summary {{ width:300px; margin-left:auto; border:1px solid #94a3b8; padding:10px; line-height:1.7; }}
      .badge {{ margin-top:8px; padding:5px 8px; display:inline-block; border:1px solid #475569; font-weight:700; font-size:11px; }}
    </style></head><body><div class="card">
      {_stamp_over_total_html(doc)}
      <div class="top">
        <div><div style="font-size:17px;font-weight:700;">{_esc(f['vendor_name'])}</div><div style="font-size:11px;opacity:.85;">GSTIN: {_esc(f.get('vendor_gstin'))}</div></div>
        <div style="text-align:right;"><div style="font-size:15px;font-weight:700;">INTERSTATE GST INVOICE</div><div style="font-size:11px;">No: {_esc(f['invoice_number'])} | Dt: {_fmt_indian_date(f['invoice_date'], 'dash')}</div></div>
      </div>
      <div class="body">
        <div style="display:flex;justify-content:space-between;">
          <div><b>Consignee / Buyer:</b><br>{_esc(f.get('buyer_name'))}<br>GSTIN: {_esc(f.get('buyer_gstin'))}</div>
          <div style="text-align:right;"><span class="badge">{status_box}</span></div>
        </div>
        <table>
          <thead><tr><th>Goods / Service</th><th>HSN</th><th class="num">Qty</th><th class="num">Rate</th><th class="num">Taxable Value</th></tr></thead>
          <tbody>{rows_html}</tbody>
        </table>
        <div class="summary">
          <div>Subtotal: <b style="float:right;">{_esc(f['subtotal'])}</b></div>
          <div>IGST (18%): <b style="float:right;">{_esc(f.get('igst') or f.get('total_tax') or '0.00')}</b></div>
          {round_line}
          <div style="border-top:2px solid #0f172a;margin-top:4px;padding-top:4px;font-size:14px;">Total Invoice Value: <b style="float:right;">INR {_esc(f['total_amount'])}</b></div>
        </div>
      </div>
    </div></body></html>"""


def _render_gst_modern_minimal(doc: dict[str, Any]) -> str:
    f = doc["fields"]
    rows_html = "".join(
        f"<tr><td>{_esc(it['description'])}</td><td class='num'>{_esc(it['quantity'])}</td>"
        f"<td class='num'>{_esc(it['unit_price'])}</td><td class='num'>{_esc(it['amount'])}</td></tr>"
        for it in f["line_items"]
    )
    tax_rows = ""
    if Decimal(str(f.get("total_tax") or "0")) > Decimal("0"):
        tax_rows = f"<div>GST Total (CGST {_esc(f.get('cgst') or '0.00')} + SGST {_esc(f.get('sgst') or '0.00')}): <b>{_esc(f['total_tax'])}</b></div>"
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
      body {{ margin:0; padding:18px; background:#fff; font-family: serif; color:#18181b; }}
      .wrap {{ width:720px; border-left:8px solid #0d9488; border-top:1px solid #d4d4d8; border-right:1px solid #d4d4d8; border-bottom:1px solid #d4d4d8; padding:22px; position:relative; }}
      .flex {{ display:flex; justify-content:space-between; }}
      table {{ width:100%; border-collapse:collapse; margin:16px 0; font-family: sans-serif; font-size:12px; }}
      th {{ text-align:left; border-bottom:2px solid #0d9488; padding:6px; }}
      td {{ padding:7px 6px; border-bottom:1px solid #e4e4e7; }}
      .num {{ text-align:right; }}
    </style></head><body><div class="wrap">
      {_stamp_over_total_html(doc)}
      <div class="flex">
        <div>
          <div style="font-size:21px;font-weight:700;color:#0f766e;">{_esc(f['vendor_name'])}</div>
          <div style="font-size:12px;color:#52525b;">{_esc(doc.get('vendor_address'))}</div>
          {f"<div style='font-size:11px;'>GSTIN: {_esc(f.get('vendor_gstin'))}</div>" if f.get('vendor_gstin') else "<div style='font-size:11px;'>Unregistered Supplier</div>"}
        </div>
        <div style="text-align:right;font-family:sans-serif;font-size:12px;">
          <div style="font-size:18px;font-weight:700;">INVOICE</div>
          <div>Ref: <b>{_esc(f['invoice_number'])}</b></div>
          <div>Issued: {_fmt_indian_date(f['invoice_date'])}</div>
          <div>Status: <b>{_esc(f['payment_status'].upper())}</b></div>
        </div>
      </div>
      <div style="margin-top:12px;font-size:12px;font-family:sans-serif;">
        Billed To: <b>{_esc(f.get('buyer_name'))}</b> {f"(GSTIN {_esc(f.get('buyer_gstin'))})" if f.get('buyer_gstin') else ""}
      </div>
      <table>
        <thead><tr><th>Description</th><th class="num">Qty</th><th class="num">Unit Price</th><th class="num">Amount</th></tr></thead>
        <tbody>{rows_html}</tbody>
      </table>
      <div style="text-align:right;font-family:sans-serif;font-size:13px;line-height:1.7;">
        <div>Subtotal: <b>{_esc(f['subtotal'])}</b></div>
        {tax_rows}
        {f"<div>Round Off: <b>{_esc(doc.get('round_off'))}</b></div>" if doc.get('round_off') not in (None, '0.00', '0', 0) else ''}
        <div style="font-size:16px;color:#0f766e;">Total Payable: <b>INR {_esc(f['total_amount'])}</b></div>
      </div>
    </div></body></html>"""


def _render_retail_thermal_receipt(doc: dict[str, Any]) -> str:
    f = doc["fields"]
    small_print = bool(doc.get("small_print"))
    base_fs = "9.5px" if small_print else "11.5px"
    rows_html = "".join(
        f"<tr><td>{_esc(it['description'])}</td><td class='num'>{_esc(it['quantity'])}</td>"
        f"<td class='num'>{_esc(it['unit_price'])}</td><td class='num'>{_esc(it['amount'])}</td></tr>"
        for it in f["line_items"]
    )
    tax_line = (
        f"<div>TAX (GST): <span style='float:right;'>{_esc(f['total_tax'])}</span></div>"
        if Decimal(str(f.get("total_tax") or "0")) > Decimal("0")
        else "<div>NON-GST RETAIL RECEIPT</div>"
    )
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
      body {{ margin:0; padding:14px; background:#fff; font-family: monospace; color:#111; }}
      .slip {{ width:390px; border:1px dashed #666; padding:14px; background:#fff; font-size:{base_fs}; position:relative; }}
      .center {{ text-align:center; }}
      .dash {{ border-top:1px dashed #333; margin:8px 0; }}
      table {{ width:100%; border-collapse:collapse; font-size:{base_fs}; }}
      th, td {{ padding:3px 2px; text-align:left; }}
      .num {{ text-align:right; }}
    </style></head><body><div class="slip">
      {_stamp_over_total_html(doc)}
      <div class="center">
        <div style="font-size:14px;font-weight:700;">{_esc(f['vendor_name'].upper())}</div>
        <div style="font-size:10px;">{_esc(doc.get('vendor_address'))}</div>
        {f"<div style='font-size:10px;'>GSTIN: {_esc(f.get('vendor_gstin'))}</div>" if f.get('vendor_gstin') else ""}
      </div>
      <div class="dash"></div>
      <div>BILL NO: {_esc(f['invoice_number'])} <span style="float:right;">DT: {_fmt_indian_date(f['invoice_date'])}</span></div>
      <div>CUSTOMER: {_esc(f.get('buyer_name') or 'WALK-IN')}</div>
      <div class="dash"></div>
      <table>
        <thead><tr><th>ITEM</th><th class="num">QTY</th><th class="num">RATE</th><th class="num">AMT</th></tr></thead>
        <tbody>{rows_html}</tbody>
      </table>
      <div class="dash"></div>
      <div>SUBTOTAL: <span style="float:right;">{_esc(f['subtotal'])}</span></div>
      {tax_line}
      {f"<div>ROUND OFF: <span style='float:right;'>{_esc(doc.get('round_off'))}</span></div>" if doc.get('round_off') not in (None, '0.00', '0', 0) else ''}
      <div style="font-size:13px;font-weight:700;margin-top:4px;">NET TOTAL: <span style="float:right;">Rs. {_esc(f['total_amount'])}</span></div>
      <div class="dash"></div>
      <div class="center">PAID VIA {_esc((f.get('payment_method') or 'CASH').upper())} | THANK YOU</div>
    </div></body></html>"""


def _render_cash_memo_handbill(doc: dict[str, Any]) -> str:
    f = doc["fields"]
    rows_html = "".join(
        f"<tr><td>{i}</td><td>{_esc(it['description'])}</td><td class='num'>{_esc(it['quantity'])}</td>"
        f"<td class='num'>{_esc(it['unit_price'])}</td><td class='num'>{_esc(it['amount'])}</td></tr>"
        for i, it in enumerate(f["line_items"], start=1)
    )
    has_tax = Decimal(str(f.get("total_tax") or "0")) > Decimal("0")
    has_round = doc.get("round_off") not in (None, "0.00", "0", 0)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
      body {{ margin:0; padding:18px; background:#fff; font-family: serif; color:#1c1917; }}
      .memo {{ width:640px; border:2px double #292524; padding:16px; background:#fffdf7; position:relative; }}
      .hdr {{ text-align:center; border-bottom:1px solid #44403c; padding-bottom:8px; }}
      table {{ width:100%; border-collapse:collapse; margin-top:10px; font-size:13px; }}
      th, td {{ border:1px solid #57534e; padding:5px 8px; }}
      .num {{ text-align:right; }}
    </style></head><body><div class="memo">
      {_stamp_over_total_html(doc)}
      <div class="hdr">
        <div style="font-size:12px;letter-spacing:2px;font-weight:700;">CASH MEMO / RECEIPT</div>
        <div style="font-size:20px;font-weight:700;">{_esc(f['vendor_name'])}</div>
        <div style="font-size:11px;">{_esc(doc.get('vendor_address'))}</div>
      </div>
      <div style="display:flex;justify-content:space-between;font-size:12px;margin-top:8px;">
        <span><b>No:</b> {_esc(f['invoice_number'])}</span>
        <span><b>M/s:</b> {_esc(f.get('buyer_name'))}</span>
        <span><b>Date:</b> {_fmt_indian_date(f['invoice_date'], 'short')}</span>
      </div>
      <table>
        <thead><tr><th>S.No</th><th>Particulars</th><th class="num">Qty</th><th class="num">Rate</th><th class="num">Amount</th></tr></thead>
        <tbody>{rows_html}</tbody>
        <tfoot>
          {f"<tr><td colspan='4' class='num'>Subtotal</td><td class='num'>{_esc(f['subtotal'])}</td></tr>" if (has_tax or has_round) else ''}
          {f"<tr><td colspan='4' class='num'>Tax</td><td class='num'>{_esc(f['total_tax'])}</td></tr>" if has_tax else ''}
          {f"<tr><td colspan='4' class='num'>Round Off</td><td class='num'>{_esc(doc.get('round_off'))}</td></tr>" if has_round else ''}
          <tr><td colspan="4" class="num"><b>TOTAL ({_esc((f.get('payment_method') or 'CASH').upper())})</b></td><td class="num"><b>Rs. {_esc(f['total_amount'])}</b></td></tr>
        </tfoot>
      </table>
    </div></body></html>"""


def _render_pharmacy_grocery_bill(doc: dict[str, Any]) -> str:
    f = doc["fields"]
    rows_html = "".join(
        f"<tr><td>{_esc(it['description'])}</td><td>{_esc(it.get('hsn_code') or '3004')}</td>"
        f"<td class='num'>{_esc(it['quantity'])}</td><td class='num'>{_esc(it['unit_price'])}</td>"
        f"<td class='num'>{_esc(it['amount'])}</td></tr>"
        for it in f["line_items"]
    )
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
      body {{ margin:0; padding:18px; background:#fff; font-family: sans-serif; color:#111; }}
      .bill {{ width:700px; border:1px solid #1e3a8a; position:relative; }}
      .banner {{ background:#1e3a8a; color:#fff; padding:10px 14px; display:flex; justify-content:space-between; }}
      .sub {{ padding:10px 14px; background:#eff6ff; font-size:12px; display:flex; justify-content:space-between; }}
      table {{ width:100%; border-collapse:collapse; font-size:12px; }}
      th, td {{ border:1px solid #bfdbfe; padding:5px 7px; }}
      th {{ background:#dbeafe; }}
      .num {{ text-align:right; }}
      .foot {{ padding:10px 14px; font-size:12px; display:flex; justify-content:space-between; background:#f8fafc; }}
    </style></head><body><div class="bill">
      {_stamp_over_total_html(doc)}
      <div class="banner">
        <div><div style="font-size:16px;font-weight:700;">{_esc(f['vendor_name'])}</div>{f"<div style='font-size:11px;'>GSTIN: {_esc(f.get('vendor_gstin'))}</div>" if f.get('vendor_gstin') else ""}</div>
        <div style="text-align:right;font-size:12px;"><b>{_esc('GST BILL / RECEIPT' if doc['doc_type']=='receipt' else 'RETAIL TAX INVOICE')}</b><br>Bill: {_esc(f['invoice_number'])} | Dt: {_fmt_indian_date(f['invoice_date'])}</div>
      </div>
      <div class="sub">
        <span><b>Customer:</b> {_esc(f.get('buyer_name'))}</span>
        <span><b>Payment:</b> {_esc(f['payment_status'].upper())} ({_esc(f.get('payment_method') or 'CREDIT')})</span>
      </div>
      <table>
        <thead><tr><th>Particulars</th><th>HSN</th><th class="num">Qty</th><th class="num">MRP/Rate</th><th class="num">Net Amt</th></tr></thead>
        <tbody>{rows_html}</tbody>
      </table>
      <div class="foot">
        <div>Subtotal: <b>{_esc(f['subtotal'])}</b> | CGST: <b>{_esc(f.get('cgst') or '0.00')}</b> | SGST: <b>{_esc(f.get('sgst') or '0.00')}</b> | Round Off: <b>{_esc(doc.get('round_off') or '0.00')}</b></div>
        <div style="font-size:14px;"><b>GRAND TOTAL: INR {_esc(f['total_amount'])}</b></div>
      </div>
    </div></body></html>"""


LAYOUT_RENDERERS = {
    "gst_tax_invoice_classic": _render_gst_tax_invoice_classic,
    "gst_interstate_wholesale": _render_gst_interstate_wholesale,
    "gst_modern_minimal": _render_gst_modern_minimal,
    "retail_thermal_receipt": _render_retail_thermal_receipt,
    "cash_memo_handbill": _render_cash_memo_handbill,
    "pharmacy_grocery_bill": _render_pharmacy_grocery_bill,
}


def render_cheque_html(doc: dict[str, Any], *, seed: int = 42) -> str:
    """Render a realistic dummy Indian cheque using SIL OFL handwriting fonts, per-char jitter, MICR band, and stamps."""
    rng = np.random.default_rng(seed)
    f = doc["fields"]
    font_idx = int(doc.get("handwriting_style_idx", seed % 3)) % len(HANDWRITING_FONTS)
    hw_family, hw_file, hw_size = HANDWRITING_FONTS[font_idx]
    sig_family, sig_file, _ = HANDWRITING_FONTS[(font_idx + 1) % len(HANDWRITING_FONTS)]

    font_path = (FONTS_DIR / hw_file).resolve().as_uri()
    sig_path = (FONTS_DIR / sig_file).resolve().as_uri()

    iso_dt = f["cheque_date"]
    yyyy, mm, dd = iso_dt.split("-")
    date_boxes = "".join(
        f"<span class='dbox'>{_jitter_chars_html(ch, rng, base_size_px=18.0, base_opacity=0.88)}</span>"
        for ch in f"{dd}{mm}{yyyy}"
    )

    payee_html = _jitter_chars_html(str(f["payee_name"]), rng, base_size_px=23.0, base_opacity=0.90)
    words_html = _jitter_chars_html(str(f["amount_in_words"]), rng, base_size_px=19.0, base_opacity=0.87)
    amt_html = _jitter_chars_html(f"{f['amount_in_figures']}/-", rng, base_size_px=21.0, base_opacity=0.92)
    sig_text = str(doc.get("signatory_name") or "R. Malhotra")
    sig_html = (
        f"<div class='sig'>{_jitter_chars_html(sig_text, rng, base_size_px=21.0, base_opacity=0.84)}</div>"
        if f.get("signature_present", True)
        else "<div class='sig-blank'></div>"
    )

    crossed_html = (
        "<div class='crossing'><span>A/C PAYEE ONLY</span></div>"
        if f.get("is_crossed", True)
        else ""
    )

    # Branch name + IFSC
    branch = _esc(doc.get("branch_name") or "Shivajinagar Branch, Pune - 411005")
    masked_acc = f"A/c No: XXXXXXXX{_esc(f.get('account_last4') or '4321')}"
    # Fake synthetic 9-digit MICR routing code kept purely on rendered cheque pixels (never written to JSON)
    fake_micr_city_bank = f"{400 + ((seed * 7) % 300):03d}002{100 + (seed % 89):03d}"
    micr_line = f"&#x2448; {_esc(f['cheque_number'])} &#x2448; &nbsp; {fake_micr_city_bank} &#x2446; &nbsp; 00{_esc(f.get('account_last4') or '4321')} &#x2448; &nbsp; 29"

    # Stamp overlapping text or branch stamp when requested
    stamp_html = ""
    if doc.get("include_stamp", True):
        overlap = bool(doc.get("stamp_overlaps_text", False))
        top_px = 148 if overlap else 225
        right_px = 230 if overlap else 310
        rot_deg = -12 if overlap else -6
        stamp_txt = (
            _esc(doc["stamp_label"])
            if doc.get("stamp_label")
            else f"{_esc(f['bank_name'].upper())}<br>CLEARED / VERIFIED"
        )
        stamp_html = (
            f"<div style=\"position:absolute;top:{top_px}px;right:{right_px}px;"
            f"border:2.5px solid rgba(29,78,216,0.58);color:rgba(29,78,216,0.62);"
            f"padding:5px 12px;font-size:11px;font-weight:700;text-align:center;"
            f"transform:rotate({rot_deg}deg);border-radius:4px;pointer-events:none;\">{stamp_txt}</div>"
        )

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
      @font-face {{
        font-family: '{hw_family}';
        src: url('{font_path}');
      }}
      @font-face {{
        font-family: '{sig_family}';
        src: url('{sig_path}');
      }}
      body {{ margin:0; padding:18px; background:#fff; font-family: sans-serif; }}
      .cheque {{
        width:920px; height:420px; box-sizing:border-box;
        border:2px solid #1e3a8a; border-radius:6px;
        background: linear-gradient(135deg, #f8fafc 0%, #eff6ff 55%, #f0fdfa 100%);
        padding:18px 24px; position:relative; overflow:hidden;
      }}
      .crossing {{
        position:absolute; top:24px; left:-34px; width:195px; text-align:center;
        transform:rotate(-35deg); border-top:2px solid #0f172a; border-bottom:2px solid #0f172a;
        font-size:10px; font-weight:700; letter-spacing:1px; padding:2px 0; color:#0f172a;
      }}
      .top-row {{ display:flex; justify-content:space-between; align-items:flex-start; }}
      .bank-block {{ margin-left:72px; }}
      .bank-name {{ font-size:18px; font-weight:700; color:#1e3a8a; }}
      .ifsc {{ font-size:11px; color:#334155; margin-top:2px; }}
      .date-wrap {{ text-align:right; }}
      .dbox {{
        display:inline-block; width:24px; height:28px; line-height:28px; text-align:center;
        border:1px solid #475569; margin-left:2px; background:#fff;
        font-family:'{hw_family}', cursive; color:#1e293b;
      }}
      .line-row {{ margin-top:20px; border-bottom:1px solid #64748b; padding-bottom:3px; display:flex; align-items:baseline; }}
      .lbl {{ font-size:12px; font-weight:700; color:#334155; width:95px; flex-shrink:0; }}
      .hw {{ font-family:'{hw_family}', cursive; color:#0f172a; line-height:1.1; }}
      .mid-grid {{ display:flex; justify-content:space-between; align-items:center; margin-top:18px; gap:20px; }}
      .words-box {{ flex:1; border-bottom:1px solid #64748b; padding-bottom:4px; }}
      .amt-box {{
        width:240px; height:46px; border:2px solid #334155; background:#fff;
        display:flex; align-items:center; padding:0 10px; gap:8px;
      }}
      .amt-hw {{ font-family:'{hw_family}', cursive; color:#0f172a; }}
      .bot-row {{ display:flex; justify-content:space-between; align-items:flex-end; margin-top:32px; }}
      .acc-box {{ border:1px solid #475569; padding:5px 10px; background:#fff; font-size:12px; font-weight:700; }}
      .sig-wrap {{ text-align:center; width:245px; }}
      .sig {{ font-family:'{sig_family}', cursive; color:#1e293b; margin-bottom:2px; }}
      .sig-blank {{ height:26px; }}
      .sig-lbl {{ border-top:1px solid #475569; font-size:10px; padding-top:3px; color:#334155; }}
      .micr-strip {{
        position:absolute; bottom:10px; left:24px; right:24px; text-align:center;
        font-family: monospace; font-size:16px; font-weight:700; letter-spacing:2px; color:#1e293b;
        background:rgba(255,255,255,0.65); padding:2px 0;
      }}
    </style></head><body><div class="cheque">
      {crossed_html}
      {stamp_html}
      <div class="top-row">
        <div class="bank-block">
          <div class="bank-name">{_esc(f['bank_name'])}</div>
          <div class="ifsc">{branch}</div>
          <div class="ifsc"><b>IFSC:</b> {_esc(f['ifsc'])} • VALID FOR 3 MONTHS FROM DATE OF ISSUE</div>
        </div>
        <div class="date-wrap">
          <div style="font-size:10px;color:#475569;margin-bottom:2px;">DATE (DDMMYYYY)</div>
          {date_boxes}
        </div>
      </div>

      <div class="line-row" style="margin-top:24px;">
        <span class="lbl">PAY</span>
        <span class="hw">{payee_html}</span>
        <span style="margin-left:auto;font-size:11px;color:#334155;">OR BEARER</span>
      </div>

      <div class="mid-grid">
        <div class="words-box">
          <span class="lbl">RUPEES </span>
          <span class="hw">{words_html}</span>
        </div>
        <div class="amt-box">
          <span style="font-weight:700;font-size:16px;">Rs.</span>
          <span class="amt-hw">{amt_html}</span>
        </div>
      </div>

      <div class="bot-row">
        <div class="acc-box">{masked_acc}</div>
        <div class="sig-wrap">
          {sig_html}
          <div class="sig-lbl">PLEASE SIGN ABOVE</div>
        </div>
      </div>

      <div class="micr-strip">{micr_line}</div>
    </div></body></html>"""


def _find_headless_browser() -> str | None:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    return shutil.which("msedge") or shutil.which("chrome")


def _crop_white_margins(img: Image.Image, pad: int = 36) -> Image.Image:
    rgb = img.convert("RGB")
    bg = Image.new("RGB", rgb.size, (255, 255, 255))
    diff = ImageChops.difference(rgb, bg)
    bbox = diff.getbbox()
    if not bbox:
        return rgb
    left = max(0, bbox[0] - pad)
    top = max(0, bbox[1] - pad)
    right = min(rgb.width, bbox[2] + pad)
    bottom = min(rgb.height, bbox[3] + pad)
    return rgb.crop((left, top, right, bottom))


def render_html_to_image(
    html_text: str,
    *,
    window_width: int = 1050,
    window_height: int = 1350,
    target_long_side: int = 2800,
) -> Image.Image:
    """Render HTML/CSS document at high DPI, then scale cleanly to target_long_side."""
    browser = _find_headless_browser()
    if browser is None:
        raise RuntimeError(
            "Headless Edge/Chrome not found; cannot render HTML template to image."
        )

    # Render at 3x device scale so vector text and borders stay sharp even at 3000+ px
    scale = 3.0 if target_long_side >= 2000 else 2.0
    with tempfile.TemporaryDirectory(prefix="synth_render_") as tmpdir:
        tmp = Path(tmpdir)
        html_path = tmp / "doc.html"
        shot_path = tmp / "shot.png"
        html_path.write_text(html_text, encoding="utf-8")

        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            f"--force-device-scale-factor={scale}",
            f"--window-size={window_width},{window_height}",
            f"--screenshot={shot_path}",
            html_path.resolve().as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        if proc.returncode != 0 or not shot_path.exists():
            raise RuntimeError(
                f"Browser render failed (rc={proc.returncode}): {proc.stderr[:300]}"
            )
        with Image.open(shot_path) as rendered:
            cropped = _crop_white_margins(rendered, pad=int(24 * scale))

    if target_long_side > 0:
        cur_long = max(cropped.size)
        if cur_long > 0 and abs(cur_long - target_long_side) > 40:
            ratio = target_long_side / float(cur_long)
            new_size = (
                max(1, int(round(cropped.width * ratio))),
                max(1, int(round(cropped.height * ratio))),
            )
            cropped = cropped.resize(new_size, Image.Resampling.LANCZOS)
    return cropped
