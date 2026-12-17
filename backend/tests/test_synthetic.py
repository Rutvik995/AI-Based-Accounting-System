from __future__ import annotations

import json
import re
from pathlib import Path

from app.validators.accounting import validate_gstin, validate_tax_split, validate_totals
from app.validators.cheque import validate_cheque_amount_match
from diagnostics.synthetic.degrade import apply_degradation
from diagnostics.synthetic.generator import generate_synthetic_batch, number_to_indian_words
from diagnostics.synthetic.templates_html import (
    INVOICE_RECEIPT_LAYOUTS,
    LAYOUT_RENDERERS,
    make_synthetic_gstin,
    render_cheque_html,
    render_html_to_image,
)
from diagnostics.templates import validate_sample_templates


def test_all_6_invoice_receipt_layouts_and_cheque_html_render() -> None:
    assert len(INVOICE_RECEIPT_LAYOUTS) >= 6
    sample_doc = {
        "doc_type": "invoice",
        "vendor_address": "Plot 14, Pune",
        "round_off": "0.25",
        "fields": {
            "vendor_name": "Kaveri Traders",
            "vendor_gstin": make_synthetic_gstin("27", 5),
            "buyer_name": "Indus Crafts Pvt Ltd",
            "buyer_gstin": make_synthetic_gstin("29", 8),
            "invoice_number": "INV-26101",
            "invoice_date": "2026-12-05",
            "due_date": "2026-12-20",
            "line_items": [
                {"description": "Paper Ream", "quantity": "2", "unit_price": "250.00", "amount": "500.00", "hsn_code": "4802"}
            ],
            "subtotal": "500.00",
            "cgst": "45.00",
            "sgst": "45.00",
            "igst": "0.00",
            "total_tax": "90.00",
            "total_amount": "590.25",
            "payment_method": "neft",
            "payment_status": "paid",
        },
    }
    assert validate_gstin(sample_doc["fields"]["vendor_gstin"])["passed"] is True
    for layout in INVOICE_RECEIPT_LAYOUTS:
        html_out = LAYOUT_RENDERERS[layout](sample_doc)
        assert "kaveri traders" in html_out.lower()
        assert "INV-26101" in html_out

    chq_html = render_cheque_html(
        {
            "signatory_name": "R. Malhotra",
            "fields": {
                "payee_name": "Meera Nair",
                "amount_in_figures": "25450.00",
                "amount_in_words": number_to_indian_words(__import__("decimal").Decimal("25450.00")),
                "cheque_date": "2026-12-05",
                "bank_name": "Kaveri Gramin Bank",
                "ifsc": "KAVB0001042",
                "cheque_number": "410200",
                "account_last4": "4321",
                "is_crossed": True,
                "signature_present": True,
            },
        }
    )
    assert "HandPayee" in chq_html
    assert "Meera Nair" in chq_html
    img = render_html_to_image(chq_html, window_width=1050, window_height=620)
    assert img.width > 500 and img.height > 200
    d1, p1 = apply_degradation(img, seed=123, profile="angled_shadow_blur")
    d2, p2 = apply_degradation(img, seed=123, profile="angled_shadow_blur")
    assert p1 == p2
    assert d1.size == d2.size


def test_generate_synthetic_batch_writes_valid_gt_and_synthetic_labels(tmp_path: Path) -> None:
    manifest = generate_synthetic_batch(
        out_dir=tmp_path,
        count=5,
        seed=42,
        reference_date="2026-12-17",
    )
    assert len(manifest) == 5

    val_report = validate_sample_templates(tmp_path)
    assert val_report["total_images"] == 5
    assert val_report["ready_count"] == 5
    assert val_report["incomplete_count"] == 0
    assert val_report["missing_json_count"] == 0

    for item in manifest:
        img_p = Path(item["image_path"])
        json_p = Path(item["json_path"])
        assert img_p.exists() and img_p.stat().st_size > 2000
        raw_text = json_p.read_text(encoding="utf-8")
        # Must NEVER contain any 9+ digit run or PAN-like leaks
        assert re.search(r"\d{9,}", raw_text) is None
        data = json.loads(raw_text)
        assert data["is_synthetic"] is True
        assert data["source"] == "synthetic"
        assert data["degradations"]["seed"] == data["seed"]

        if data["doc_type"] == "cheque":
            amt_chk = validate_cheque_amount_match(
                data["fields"]["amount_in_words"],
                data["fields"]["amount_in_figures"],
            )
            assert amt_chk["passed"] is True
        else:
            assert validate_tax_split(data["fields"])["passed"] is True
            if data.get("round_off") is None:
                assert validate_totals(data["fields"])["passed"] is True
