from __future__ import annotations

import argparse
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import numpy as np

from app.core.scrubber import scrub_data
from diagnostics.synthetic.degrade import apply_degradation
from diagnostics.synthetic.templates_html import (
    HANDWRITING_FONTS,
    INVOICE_RECEIPT_LAYOUTS,
    LAYOUT_RENDERERS,
    make_synthetic_gstin,
    render_cheque_html,
    render_html_to_image,
)

# Completely invented placeholder entities (never real businesses or people).
_INVENTED_VENDORS: tuple[tuple[str, str, str], ...] = (
    ("Kaveri Stationery Traders", "27", "Plot 14, MIDC Industrial Estate, Pune"),
    ("Vindhya Cloud Systems LLP", "29", "Suite 402, Tech Park Phase II, Bengaluru"),
    ("Narmada Office Depot", "24", "Shop 8, Trade Plaza Ring Road, Ahmedabad"),
    ("Saffron Spice Wholesale", "07", "B-22 Market Yard Sector 5, New Delhi"),
    ("Deccan Packaging Co.", "36", "Unit 9, Industrial Corridor, Hyderabad"),
    ("Godavari Paper House", "27", "112 Station Bazar Lane, Nashik"),
)

_INVENTED_BUYERS: tuple[tuple[str, str], ...] = (
    ("Indus Crafts Pvt Ltd", "27"),
    ("Aravalli Traders", "07"),
    ("Mahanadi Foods Co.", "29"),
    ("Malabar Timber Works", "32"),
)

_INVENTED_BANKS: tuple[tuple[str, str, str], ...] = (
    ("Kaveri Gramin Bank", "KAVB0001042", "Shivajinagar Branch, Pune"),
    ("Sahyadri Mercantile Bank", "SAHY0002318", "Navrangpura Branch, Ahmedabad"),
    ("Deccan Citizen Bank", "DECB0004509", "Indiranagar Branch, Bengaluru"),
)

_INVENTED_PAYEES: tuple[str, ...] = (
    "Rohan Deshmukh",
    "Meera Nair",
    "Arjun Kulkarni",
    "Kaveri Stationery Traders",
    "Narmada Office Depot",
)

_CATALOG_ITEMS: tuple[tuple[str, str, Decimal, Decimal], ...] = (
    ("A4 Copier Paper Ream", "4802", Decimal("245.50"), Decimal("4")),
    ("Ballpoint Ink Pens Pack", "9608", Decimal("89.25"), Decimal("3")),
    ("Printer Toner Cartridge", "8443", Decimal("1490.00"), Decimal("2")),
    ("LED Desk Lamp", "9405", Decimal("640.75"), Decimal("2")),
    ("Shipping Carton Boxes", "4819", Decimal("48.40"), Decimal("10")),
    ("Spiral Register Notebooks", "4820", Decimal("75.60"), Decimal("5")),
    ("USB Barcode Scanner", "8471", Decimal("1850.00"), Decimal("1")),
    ("Packaging Adhesive Tape", "3919", Decimal("55.20"), Decimal("6")),
)

_UNITS = (
    "",
    "One",
    "Two",
    "Three",
    "Four",
    "Five",
    "Six",
    "Seven",
    "Eight",
    "Nine",
    "Ten",
    "Eleven",
    "Twelve",
    "Thirteen",
    "Fourteen",
    "Fifteen",
    "Sixteen",
    "Seventeen",
    "Eighteen",
    "Nineteen",
)
_TENS = ("", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety")


def _two_digits_words(n: int) -> str:
    if n < 20:
        return _UNITS[n]
    return f"{_TENS[n // 10]} {_UNITS[n % 10]}".strip()


def number_to_indian_words_plain(n: int) -> str:
    if n < 100:
        return _two_digits_words(n)
    return f"{_UNITS[n // 100]} Hundred {_two_digits_words(n % 100)}".strip()


def number_to_indian_words(amount: Decimal) -> str:
    """Convert positive Decimal amount to Indian English currency words."""
    q = amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    whole = int(q)
    paise = int((q - Decimal(whole)) * 100)

    parts: list[str] = []
    crore = whole // 10_000_000
    whole %= 10_000_000
    lakh = whole // 100_000
    whole %= 100_000
    thousand = whole // 1_000
    whole %= 1_000
    hundred = whole // 100
    rem = whole % 100

    if crore:
        parts.append(f"{number_to_indian_words_plain(crore)} Crore")
    if lakh:
        parts.append(f"{_two_digits_words(lakh)} Lakh")
    if thousand:
        parts.append(f"{_two_digits_words(thousand)} Thousand")
    if hundred:
        parts.append(f"{_UNITS[hundred]} Hundred")
    if rem:
        if parts:
            parts.append("and")
        parts.append(_two_digits_words(rem))

    words = " ".join(parts) if parts else "Zero"
    if paise:
        words = f"{words} and {_two_digits_words(paise)} Paise"
    return f"{words} Only"


def _q2(val: Decimal) -> Decimal:
    return val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _build_invoice_or_receipt_spec(
    idx: int,
    rng: np.random.Generator,
    *,
    doc_type: str,
    layout: str,
    use_gst: bool,
    interstate: bool,
    with_round_off: bool,
    payment_status: str,
    reference_date: str,
    stamp_over_total: bool = False,
    small_print: bool = False,
) -> dict[str, Any]:
    v_name, v_state, v_addr = _INVENTED_VENDORS[idx % len(_INVENTED_VENDORS)]
    b_name, b_state = _INVENTED_BUYERS[(idx + 1) % len(_INVENTED_BUYERS)]
    if interstate and b_state == v_state:
        b_state = "29" if v_state != "29" else "07"

    chosen_idxs = rng.choice(len(_CATALOG_ITEMS), size=3, replace=False)
    items: list[dict[str, Any]] = []
    subtotal = Decimal("0.00")
    for ci in chosen_idxs:
        desc, hsn, base_rate, base_qty = _CATALOG_ITEMS[int(ci)]
        qty = base_qty
        rate = base_rate + (Decimal("0.17") if with_round_off else Decimal("0.00"))
        amt = _q2(qty * rate)
        subtotal += amt
        items.append(
            {
                "description": desc,
                "quantity": str(int(qty)),
                "unit_price": f"{rate:.2f}",
                "amount": f"{amt:.2f}",
                "hsn_code": hsn if use_gst else None,
            }
        )

    cgst = sgst = igst = total_tax = Decimal("0.00")
    if use_gst:
        if interstate:
            igst = _q2(subtotal * Decimal("0.18"))
            total_tax = igst
        else:
            cgst = _q2(subtotal * Decimal("0.09"))
            sgst = _q2(subtotal * Decimal("0.09"))
            total_tax = cgst + sgst

    raw_total = subtotal + total_tax
    round_off = Decimal("0.00")
    if with_round_off:
        rounded = raw_total.quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        round_off = _q2(rounded - raw_total)
        if round_off == Decimal("0.00"):
            round_off = Decimal("0.42")
        total_amount = _q2(raw_total + round_off)
    else:
        total_amount = _q2(raw_total)

    day = 1 + (idx * 3) % 15
    inv_date = f"2026-12-{day:02d}"
    due_date = f"2026-12-{min(28, day + 14):02d}" if payment_status == "unpaid" else None
    pay_method = ("upi" if idx % 2 else "cash") if payment_status == "paid" and doc_type == "receipt" else (
        "neft" if payment_status == "paid" else None
    )

    fields = {
        "vendor_name": v_name,
        "vendor_gstin": make_synthetic_gstin(v_state, idx + 10) if use_gst else None,
        "buyer_name": b_name,
        "buyer_gstin": make_synthetic_gstin(b_state, idx + 40) if (use_gst and doc_type == "invoice") else None,
        "invoice_number": f"{'INV' if doc_type == 'invoice' else 'RCP'}-26{100 + idx}",
        "invoice_date": inv_date,
        "due_date": due_date,
        "line_items": items,
        "subtotal": f"{subtotal:.2f}",
        "cgst": f"{cgst:.2f}" if use_gst and not interstate else ("0.00" if use_gst else None),
        "sgst": f"{sgst:.2f}" if use_gst and not interstate else ("0.00" if use_gst else None),
        "igst": f"{igst:.2f}" if use_gst and interstate else ("0.00" if use_gst else None),
        "total_tax": f"{total_tax:.2f}",
        "total_amount": f"{total_amount:.2f}",
        "currency": "INR",
        "payment_method": pay_method,
        "payment_status": payment_status,
    }
    return {
        "doc_type": doc_type,
        "layout": layout,
        "vendor_address": v_addr,
        "round_off": f"{round_off:.2f}" if with_round_off else None,
        "stamp_over_total": stamp_over_total,
        "stamp_text": "PAID / VERIFIED" if payment_status == "paid" else "RECEIVED GOODS",
        "small_print": small_print,
        "reference_date": reference_date,
        "fields": fields,
    }


def _build_cheque_spec(
    idx: int,
    *,
    reference_date: str,
    stamp_overlaps_text: bool = False,
) -> dict[str, Any]:
    bank_name, ifsc, branch = _INVENTED_BANKS[idx % len(_INVENTED_BANKS)]
    payee = _INVENTED_PAYEES[idx % len(_INVENTED_PAYEES)]
    amounts = (Decimal("25450.00"), Decimal("102000.00"), Decimal("8750.50"), Decimal("43200.00"))
    amt = amounts[idx % len(amounts)]
    words = number_to_indian_words(amt)
    day = 2 + (idx * 4) % 14
    chq_date = f"2026-12-{day:02d}"
    last4 = f"{3100 + ((idx * 71) % 6800):04d}"
    chq_no = f"{410200 + idx * 111:06d}"

    return {
        "doc_type": "cheque",
        "layout": "indian_bank_cheque_handwritten",
        "branch_name": branch,
        "signatory_name": "R. Malhotra",
        "handwriting_style_idx": idx % len(HANDWRITING_FONTS),
        "include_stamp": True,
        "stamp_overlaps_text": stamp_overlaps_text,
        "reference_date": reference_date,
        "fields": {
            "payee_name": payee,
            "amount_in_figures": f"{amt:.2f}",
            "amount_in_words": words,
            "cheque_date": chq_date,
            "bank_name": bank_name,
            "ifsc": ifsc,
            "cheque_number": chq_no,
            "account_last4": last4,
            "is_crossed": True,
            "signature_present": True,
        },
    }


# Plan covers varied high/mid resolutions (1200-1800 and 2500-3500) + all hard cases.
# Tuple: (doc_type, layout, gst, interstate, round_off, pay_status, deg_profile, target_long_side, stamp_over_total, small_print)
_PREVIEW_PLAN = (
    ("invoice", "gst_tax_invoice_classic", True, False, False, "paid", "phone_photo_mild", 3200, True, False),
    ("invoice", "gst_interstate_wholesale", True, True, True, "unpaid", "partial_glare", 2850, False, False),
    ("receipt", "retail_thermal_receipt", False, False, False, "paid", "folded_crease", 1550, False, True),
    ("receipt", "cash_memo_handbill", False, False, True, "paid", "cropped_edge", 2950, False, False),
    ("cheque", "indian_bank_cheque_handwritten", False, False, False, "unknown", "angled_shadow_blur", 3150, True, False),
)


def _balanced_plan_for_count(count: int, rng: np.random.Generator) -> list[tuple[Any, ...]]:
    if count <= len(_PREVIEW_PLAN):
        return list(_PREVIEW_PLAN[:count])

    # Build a rich, evenly balanced plan across invoices, receipts, cheques, sizes, and hard cases
    hard_profiles = (
        "clean_scan",
        "phone_photo_mild",
        "angled_shadow_blur",
        "thermal_faded",
        "cropped_edge",
        "partial_glare",
        "folded_crease",
        "tilted_small_print",
    )
    high_sizes = (2600, 2900, 3150, 3400)
    mid_sizes = (1300, 1500, 1750)

    n_inv = count // 3
    n_rcp = count // 3
    n_chq = count - n_inv - n_rcp

    plan: list[tuple[Any, ...]] = []
    for k in range(n_inv):
        layout = INVOICE_RECEIPT_LAYOUTS[k % 3] if k % 4 != 3 else "pharmacy_grocery_bill"
        use_gst = k % 5 != 4
        interstate = layout == "gst_interstate_wholesale"
        rnd = (k % 2 == 1)
        pay_st = "unpaid" if (k % 3 == 1) else "paid"
        prof = hard_profiles[k % len(hard_profiles)]
        sz = high_sizes[k % len(high_sizes)] if k % 3 != 2 else mid_sizes[k % len(mid_sizes)]
        stamp_tot = (k % 4 == 1)
        plan.append(("invoice", layout, use_gst, interstate, rnd, pay_st, prof, sz, stamp_tot, False))

    for k in range(n_rcp):
        layout = INVOICE_RECEIPT_LAYOUTS[3 + (k % 3)]
        use_gst = layout == "pharmacy_grocery_bill"
        rnd = (k % 2 == 0)
        prof = hard_profiles[(k + 3) % len(hard_profiles)]
        sz = mid_sizes[k % len(mid_sizes)] if layout == "retail_thermal_receipt" else high_sizes[k % len(high_sizes)]
        small_p = layout == "retail_thermal_receipt" and (k % 2 == 0)
        stamp_tot = (k % 5 == 2)
        plan.append(("receipt", layout, use_gst, False, rnd, "paid", prof, sz, stamp_tot, small_p))

    for k in range(n_chq):
        prof = hard_profiles[(k + 1) % len(hard_profiles)]
        if prof == "thermal_faded":
            prof = "angled_shadow_blur"
        sz = high_sizes[k % len(high_sizes)] if k % 4 != 3 else mid_sizes[k % len(mid_sizes)]
        stamp_ov = (k % 2 == 0)
        plan.append(("cheque", "indian_bank_cheque_handwritten", False, False, False, "unknown", prof, sz, stamp_ov, False))

    # Deterministic shuffle for storage diversity while keeping index stems readable
    order = rng.permutation(len(plan))
    return [plan[int(idx)] for idx in order]


def generate_synthetic_batch(
    *,
    out_dir: Path,
    count: int = 5,
    seed: int = 42,
    reference_date: str = "2026-12-17",
    flat: bool = False,
) -> list[dict[str, Any]]:
    """Generate `count` synthetic degraded documents + paired ground-truth JSONs (split=dev)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    plan = _balanced_plan_for_count(count, rng)
    manifest: list[dict[str, Any]] = []

    for i, item_cfg in enumerate(plan):
        item_seed = seed + i * 97 + 7
        (
            dtype,
            layout,
            use_gst,
            interstate,
            rnd_off,
            pay_stat,
            deg_profile,
            target_long_side,
            stamp_over,
            small_print,
        ) = item_cfg

        if dtype == "cheque":
            spec = _build_cheque_spec(
                i,
                reference_date=reference_date,
                stamp_overlaps_text=stamp_over,
            )
            html_str = render_cheque_html(spec, seed=item_seed)
            win_w, win_h = 1040, 560
        else:
            spec = _build_invoice_or_receipt_spec(
                i,
                rng,
                doc_type=dtype,
                layout=layout,
                use_gst=use_gst,
                interstate=interstate,
                with_round_off=rnd_off,
                payment_status=pay_stat,
                reference_date=reference_date,
                stamp_over_total=stamp_over,
                small_print=small_print,
            )
            renderer = LAYOUT_RENDERERS[layout]
            html_str = renderer(spec)
            win_w, win_h = (520, 1100) if layout == "retail_thermal_receipt" else (920, 1200)

        clean_img = render_html_to_image(
            html_str,
            window_width=win_w,
            window_height=win_h,
            target_long_side=target_long_side,
        )
        base_size = [clean_img.width, clean_img.height]
        degraded_img, deg_params = apply_degradation(
            clean_img,
            seed=item_seed,
            profile=deg_profile,
        )
        final_size = [degraded_img.width, degraded_img.height]

        sub_dir = out_dir if flat else (out_dir / dtype)
        sub_dir.mkdir(parents=True, exist_ok=True)
        stem = f"syn_{dtype}_{i + 1:03d}"
        img_path = sub_dir / f"{stem}.jpg"
        json_path = sub_dir / f"{stem}.json"

        degraded_img.save(img_path, format="JPEG", quality=int(deg_params["jpeg_quality"]))

        gt_payload = scrub_data(
            {
                "doc_type": dtype,
                "split": "dev",
                "is_synthetic": True,
                "source": "synthetic",
                "is_control": False,
                "reference_date": reference_date,
                "layout": layout,
                "seed": item_seed,
                "target_long_side": target_long_side,
                "base_size_px": base_size,
                "final_size_px": final_size,
                "hard_case": {
                    "profile": deg_profile,
                    "stamp_over_text": stamp_over,
                    "small_print": small_print,
                },
                "degradations": deg_params,
                "fields": spec["fields"],
                "round_off": spec.get("round_off"),
            }
        )
        json_path.write_text(json.dumps(gt_payload, indent=2) + "\n", encoding="utf-8")

        manifest.append(
            {
                "stem": stem,
                "doc_type": dtype,
                "split": "dev",
                "layout": layout,
                "image_path": str(img_path),
                "json_path": str(json_path),
                "base_size_px": f"{base_size[0]}x{base_size[1]}",
                "final_size_px": f"{final_size[0]}x{final_size[1]}",
                "degradation": deg_params,
                "stamp_over_text": stamp_over,
                "payment_status": spec["fields"].get("payment_status"),
                "round_off": spec.get("round_off"),
            }
        )

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic Indian financial documents (split=dev) with seeded degradations"
    )
    parser.add_argument("--out", default="diagnostics/synthetic/preview", help="Output folder")
    parser.add_argument("--count", type=int, default=5, help="Number of documents to generate")
    parser.add_argument("--seed", type=int, default=42, help="Master random seed")
    parser.add_argument("--reference-date", default="2026-12-17", help="Pinned ISO reference date")
    parser.add_argument("--flat", action="store_true", help="Write directly into --out without type subfolders")
    args = parser.parse_args()

    manifest = generate_synthetic_batch(
        out_dir=Path(args.out),
        count=args.count,
        seed=args.seed,
        reference_date=args.reference_date,
        flat=args.flat,
    )
    print(json.dumps({"generated": len(manifest), "samples": manifest}, indent=2))


if __name__ == "__main__":
    main()
