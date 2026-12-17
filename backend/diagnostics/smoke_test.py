from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import groq
from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, ValidationError

from app.core.config import settings
from app.core.scrubber import scrub_data, scrub_text

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class SmokeTestSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")

    doc_type: str
    vendor_name: str | None = None
    invoice_number: str | None = None
    total_amount: Decimal | None = None


@dataclass
class ModelSmokeResult:
    model_id: str
    owned_by: str
    context_window: int | None
    accepts_images: bool
    image_json_works: bool
    text_json_works: bool
    reasoning_mixed_in_content: bool
    has_separate_reasoning_field: bool
    vision_extracted_correctly: bool | None
    max_images_tested: int
    image_latency_ms: int | None
    text_latency_ms: int | None
    tokens_in: int
    tokens_out: int
    reasoning_tokens: int
    finish_reason: str | None
    sample_raw_preview: str | None
    image_error: str | None
    text_error: str | None


def _make_smoke_image_data_uri() -> str:
    img = Image.new("RGB", (480, 220), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 470, 210], outline=(0, 0, 0), width=2)
    draw.text((25, 30), "TAX INVOICE", fill=(0, 0, 0))
    draw.text((25, 70), "Vendor: PaperMart India", fill=(0, 0, 0))
    draw.text((25, 110), "Invoice No: INV-101", fill=(0, 0, 0))
    draw.text((25, 150), "Total Amount: 500.00 INR", fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _tiny_dummy_image_data_uri(label: int) -> str:
    img = Image.new("RGB", (120, 80), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((10, 30), f"Page {label}", fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _strip_fences(raw: str) -> str:
    m = _CODE_FENCE_RE.match(raw.strip())
    return m.group(1).strip() if m else raw.strip()


def _detect_reasoning_and_parse(raw_text: str) -> tuple[bool, bool, SmokeTestSchema | None, str | None]:
    has_think_tags = bool(_THINK_TAG_RE.search(raw_text))
    cleaned = _strip_fences(raw_text)
    if not cleaned.startswith("{"):
        # Non-JSON prose/reasoning text before a JSON object
        brace_idx = cleaned.find("{")
        prose_mixed = brace_idx > 0 or has_think_tags
        if brace_idx == -1:
            return prose_mixed, False, None, "No JSON object found in output"
    else:
        prose_mixed = has_think_tags

    try:
        parsed_obj = json.loads(cleaned, parse_float=Decimal)
        if not isinstance(parsed_obj, dict):
            return prose_mixed, False, None, "Top-level JSON is not an object"
        validated = SmokeTestSchema.model_validate(parsed_obj)
        return prose_mixed, True, validated, None
    except (json.JSONDecodeError, ValidationError, ValueError) as exc:
        return True if has_think_tags or not cleaned.startswith("{") else prose_mixed, False, None, str(exc)


def _probe_max_images(client: Any, model_id: str, *, cap: int = 6) -> tuple[int, str | None]:
    max_ok = 1
    for count in (2, 3, 4, 5, 6):
        if count > cap:
            break
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    'Return ONLY JSON: {"doc_type": "invoice", "vendor_name": null, '
                    '"invoice_number": null, "total_amount": null}'
                ),
            }
        ]
        for idx in range(count):
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": _tiny_dummy_image_data_uri(idx + 1)},
                }
            )
        try:
            client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": content}],
                temperature=0.0,
                max_tokens=120,
                response_format={"type": "json_object"},
            )
            max_ok = count
        except Exception as exc:
            return max_ok, scrub_text(str(exc))
        time.sleep(0.4)
    return max_ok, None


def run_model_smoke_test(
    *,
    api_key: str | None = None,
    out_dir: Path | None = None,
    probe_max_imgs: bool = True,
) -> dict[str, Any]:
    """List every Groq model on the configured key and test image + JSON capability."""
    key = api_key or settings.GROQ_API_KEY
    if not key:
        raise RuntimeError("GROQ_API_KEY is missing from environment / .env")

    client = groq.Groq(api_key=key)
    listed = sorted(client.models.list().data, key=lambda m: m.id)
    smoke_img_uri = _make_smoke_image_data_uri()

    img_prompt = (
        "Read the invoice image and return ONLY a JSON object with keys "
        '{"doc_type": "invoice", "vendor_name": string|null, "invoice_number": string|null, '
        '"total_amount": number|null}.'
    )
    txt_prompt = (
        "Extract fields from text 'TAX INVOICE Vendor: PaperMart India Invoice No: INV-101 "
        "Total: 500.00 INR' and return ONLY a JSON object with keys "
        '{"doc_type": "invoice", "vendor_name": string|null, "invoice_number": string|null, '
        '"total_amount": number|null}.'
    )

    results: list[ModelSmokeResult] = []
    for model_meta in listed:
        mid = model_meta.id
        owner = str(getattr(model_meta, "owned_by", "") or "")
        ctx = getattr(model_meta, "context_window", None)

        accepts_images = False
        image_json_works = False
        text_json_works = False
        reasoning_mixed = False
        separate_reasoning = False
        vision_correct: bool | None = None
        max_images = 0
        img_latency: int | None = None
        txt_latency: int | None = None
        tokens_in = 0
        tokens_out = 0
        reasoning_tokens = 0
        finish_reason: str | None = None
        preview: str | None = None
        img_err: str | None = None
        txt_err: str | None = None

        # 1) Image + JSON test
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=mid,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": img_prompt},
                            {"type": "image_url", "image_url": {"url": smoke_img_uri}},
                        ],
                    }
                ],
                temperature=0.0,
                max_tokens=300,
                response_format={"type": "json_object"},
            )
            img_latency = int((time.perf_counter() - t0) * 1000)
            accepts_images = True
            max_images = 1
            msg = resp.choices[0].message
            finish_reason = getattr(resp.choices[0], "finish_reason", None)
            raw = msg.content or ""
            if getattr(msg, "reasoning", None):
                separate_reasoning = True
            usage = getattr(resp, "usage", None)
            tokens_in += int(getattr(usage, "prompt_tokens", 0) or 0)
            tokens_out += int(getattr(usage, "completion_tokens", 0) or 0)
            details = getattr(usage, "completion_tokens_details", None)
            if details is not None:
                reasoning_tokens += int(getattr(details, "reasoning_tokens", 0) or 0)
            mixed, ok_json, parsed, parse_err = _detect_reasoning_and_parse(raw)
            reasoning_mixed = mixed
            image_json_works = ok_json
            if parse_err:
                img_err = parse_err
            if parsed is not None:
                text_json_works = True
                vision_correct = (
                    parsed.doc_type.lower() == "invoice"
                    and parsed.total_amount == Decimal("500.00")
                    and (parsed.invoice_number or "").upper() == "INV-101"
                )
            preview = scrub_text(raw[:240])
        except Exception as exc:
            img_latency = int((time.perf_counter() - t0) * 1000)
            img_err = scrub_text(str(exc))

        time.sleep(0.3)

        # 2) Text-only JSON test (always test chat-capable or non-image models cleanly)
        if not accepts_images:
            t1 = time.perf_counter()
            try:
                resp_t = client.chat.completions.create(
                    model=mid,
                    messages=[{"role": "user", "content": txt_prompt}],
                    temperature=0.0,
                    max_tokens=300,
                    response_format={"type": "json_object"},
                )
                txt_latency = int((time.perf_counter() - t1) * 1000)
                msg_t = resp_t.choices[0].message
                if finish_reason is None:
                    finish_reason = getattr(resp_t.choices[0], "finish_reason", None)
                raw_t = msg_t.content or ""
                if getattr(msg_t, "reasoning", None):
                    separate_reasoning = True
                usage_t = getattr(resp_t.choices[0], "usage", None) if False else getattr(resp_t, "usage", None)
                tokens_in += int(getattr(usage_t, "prompt_tokens", 0) or 0)
                tokens_out += int(getattr(usage_t, "completion_tokens", 0) or 0)
                details_t = getattr(usage_t, "completion_tokens_details", None)
                if details_t is not None:
                    reasoning_tokens += int(getattr(details_t, "reasoning_tokens", 0) or 0)
                mixed_t, ok_json_t, _parsed_t, parse_err_t = _detect_reasoning_and_parse(raw_t)
                reasoning_mixed = reasoning_mixed or mixed_t
                text_json_works = ok_json_t
                if parse_err_t:
                    txt_err = parse_err_t
                if preview is None:
                    preview = scrub_text(raw_t[:240])
            except Exception as exc:
                txt_latency = int((time.perf_counter() - t1) * 1000)
                txt_err = scrub_text(str(exc))

        # 3) Max images probe for confirmed vision models
        if accepts_images and probe_max_imgs:
            max_images, limit_err = _probe_max_images(client, mid, cap=6)
            if limit_err and not img_err:
                img_err = f"max_images stopped at {max_images}: {limit_err}"

        results.append(
            ModelSmokeResult(
                model_id=mid,
                owned_by=owner,
                context_window=ctx,
                accepts_images=accepts_images,
                image_json_works=image_json_works,
                text_json_works=text_json_works,
                reasoning_mixed_in_content=reasoning_mixed,
                has_separate_reasoning_field=separate_reasoning,
                vision_extracted_correctly=vision_correct,
                max_images_tested=max_images,
                image_latency_ms=img_latency,
                text_latency_ms=txt_latency,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                reasoning_tokens=reasoning_tokens,
                finish_reason=finish_reason,
                sample_raw_preview=preview,
                image_error=img_err,
                text_error=txt_err,
            )
        )
        time.sleep(0.3)

    vision_candidates = [
        r
        for r in results
        if r.accepts_images and r.image_json_works and not r.reasoning_mixed_in_content
    ]
    if not vision_candidates:
        vision_candidates = [r for r in results if r.accepts_images and r.image_json_works]
    vision_candidates.sort(
        key=lambda r: (
            not bool(r.vision_extracted_correctly),
            r.reasoning_mixed_in_content,
            r.image_latency_ms or 999999,
        )
    )

    text_candidates = [
        r for r in results if r.text_json_works and not r.reasoning_mixed_in_content
    ]
    if not text_candidates:
        text_candidates = [r for r in results if r.text_json_works]
    # Prefer dedicated large text model over vision if comparable
    text_candidates.sort(
        key=lambda r: (
            r.reasoning_mixed_in_content,
            0 if "120b" in r.model_id else (1 if "27b" in r.model_id else 2),
            (r.text_latency_ms or r.image_latency_ms or 999999),
        )
    )

    payload = scrub_data(
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "configured_env_vision_model": settings.GROQ_VISION_MODEL,
            "configured_env_text_model": settings.GROQ_TEXT_MODEL,
            "recommended_vision_model": vision_candidates[0].model_id if vision_candidates else None,
            "recommended_text_model": text_candidates[0].model_id if text_candidates else None,
            "models": [asdict(r) for r in results],
        }
    )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "smoke_test.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        csv_path = out_dir / "smoke_test.csv"
        fieldnames = list(ModelSmokeResult.__dataclass_fields__.keys())
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in payload["models"]:
                writer.writerow(row)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 0.5 Groq model smoke test")
    parser.add_argument("--out", default="diagnostics/out", help="Output directory")
    parser.add_argument(
        "--no-max-images-probe",
        action="store_true",
        help="Skip multi-image count probing on vision models",
    )
    args = parser.parse_args()
    report = run_model_smoke_test(
        out_dir=Path(args.out),
        probe_max_imgs=not args.no_max_images_probe,
    )
    print(f"Recommended vision model: {report['recommended_vision_model']}")
    print(f"Recommended text model:   {report['recommended_text_model']}")
    print(f"Saved results to {Path(args.out) / 'smoke_test.json'}")
    for m in report["models"]:
        print(
            f" - {m['model_id']}: img={m['accepts_images']}, img_json={m['image_json_works']}, "
            f"txt_json={m['text_json_works']}, think_mixed={m['reasoning_mixed_in_content']}, "
            f"max_imgs={m['max_images_tested']}, lat_img={m['image_latency_ms']}ms, "
            f"lat_txt={m['text_latency_ms']}ms, err={m['image_error'] or m['text_error']}"
        )


if __name__ == "__main__":
    main()
