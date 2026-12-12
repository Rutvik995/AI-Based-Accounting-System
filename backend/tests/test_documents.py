from __future__ import annotations

import io
import uuid
from pathlib import Path

import cv2
import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy import delete, select

from datetime import datetime, timezone

from app.api.documents import MAX_UPLOAD_BYTES, _detect_file_type
from app.core.config import settings
from app.core.security import create_access_token, get_current_user, hash_password
from app.db.session import SessionLocal, get_db
from app.main import app
from app.models.entities import Document, Organization, User
from app.models.enums import DocStatus, DocType
from app.services.preprocess import (
    _estimate_skew_angle,
    batch_pages_for_llm,
    preprocess_document,
)


def _make_synthetic_invoice_image(
    width: int = 800,
    height: int = 500,
    tilt_deg: float = 0.0,
) -> Image.Image:
    """Create a synthetic blank-template invoice image (no real data)."""
    arr = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.rectangle(arr, (40, 40), (width - 40, height - 40), (30, 30, 30), 2)
    cv2.putText(
        arr,
        "SYNTHETIC TAX INVOICE #0001",
        (70, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        2,
    )
    cv2.putText(
        arr,
        "TOTAL INR 1180.00",
        (70, 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        2,
    )
    if tilt_deg != 0.0:
        matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), tilt_deg, 1.0)
        arr = cv2.warpAffine(
            arr,
            matrix,
            (width, height),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
    return Image.fromarray(arr, mode="RGB")


def _make_synthetic_pdf_bytes(num_pages: int) -> bytes:
    """Create a synthetic multi-page PDF in memory using Pillow."""
    pages: list[Image.Image] = []
    for idx in range(1, num_pages + 1):
        img = Image.new("RGB", (600, 800), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([30, 30, 570, 770], outline=(0, 0, 0), width=3)
        draw.text((60, 80), f"SYNTHETIC SAMPLE PAGE {idx}", fill=(0, 0, 0))
        pages.append(img)

    buf = io.BytesIO()
    pages[0].save(buf, format="PDF", save_all=True, append_images=pages[1:])
    return buf.getvalue()


def test_preprocess_exif_resize_and_ocr_variant(tmp_path: Path) -> None:
    # Create a 2400x1200 image with EXIF Orientation=6 (90 deg CW -> should transpose to 1200x2400, then resize to 800x1600)
    src_path = tmp_path / "oversized_exif.jpg"
    img = _make_synthetic_invoice_image(width=2400, height=1200)
    exif = Image.Exif()
    exif[274] = 6  # Orientation: Rotate 90 CW
    img.save(src_path, format="JPEG", exif=exif)

    out_dir = tmp_path / "pages"
    result = preprocess_document(
        src_path,
        output_dir=out_dir,
        max_image_side=1600,
        include_ocr_variant=True,
    )

    assert result.page_count == 1
    assert len(result.page_paths) == 1
    assert len(result.ocr_page_paths) == 1
    assert result.page_paths[0].suffix == ".jpg"
    assert result.ocr_page_paths[0].name == "page_001_ocr.jpg"

    with Image.open(result.page_paths[0]) as out_img:
        assert out_img.format == "JPEG"
        assert max(out_img.size) == 1600
        # Transposed portrait dimensions (800 x 1600)
        assert out_img.size == (800, 1600)

    with Image.open(result.ocr_page_paths[0]) as ocr_img:
        assert ocr_img.format == "JPEG"
        assert ocr_img.size == (800, 1600)


def test_preprocess_auto_deskew(tmp_path: Path) -> None:
    src_path = tmp_path / "tilted.png"
    tilted = _make_synthetic_invoice_image(width=900, height=400, tilt_deg=6.0)
    tilted.save(src_path, format="PNG")

    before_gray = cv2.cvtColor(np.array(tilted), cv2.COLOR_RGB2GRAY)
    assert abs(_estimate_skew_angle(before_gray)) >= 4.0

    result = preprocess_document(src_path, output_dir=tmp_path / "pages")
    assert result.page_count == 1

    with Image.open(result.page_paths[0]) as fixed:
        after_gray = cv2.cvtColor(np.array(fixed), cv2.COLOR_RGB2GRAY)
        assert abs(_estimate_skew_angle(after_gray)) < 1.5


def test_preprocess_pdf_and_llm_batching_rules(tmp_path: Path) -> None:
    pdf_2_pages = tmp_path / "two_pages.pdf"
    pdf_2_pages.write_bytes(_make_synthetic_pdf_bytes(2))
    res_2 = preprocess_document(pdf_2_pages, output_dir=tmp_path / "pages_2")
    assert res_2.page_count == 2
    batches_2 = batch_pages_for_llm(res_2.page_paths)
    assert len(batches_2) == 1
    assert len(batches_2[0]) == 2

    pdf_5_pages = tmp_path / "five_pages.pdf"
    pdf_5_pages.write_bytes(_make_synthetic_pdf_bytes(5))
    res_5 = preprocess_document(pdf_5_pages, output_dir=tmp_path / "pages_5")
    assert res_5.page_count == 5
    # Longer than 3 pages must be processed page by page
    batches_5 = batch_pages_for_llm(res_5.page_paths)
    assert len(batches_5) == 5
    assert all(len(batch) == 1 for batch in batches_5)


def test_detect_file_type_validation() -> None:
    assert _detect_file_type(b"\x89PNG\r\n\x1a\n...", "bill.png", "image/png") == (
        "image/png",
        ".png",
    )
    assert _detect_file_type(b"\xff\xd8\xff\xe0...", "bill.jpg", "image/jpeg") == (
        "image/jpeg",
        ".jpg",
    )
    assert _detect_file_type(b"%PDF-1.7...", "statement.pdf", "application/pdf") == (
        "application/pdf",
        ".pdf",
    )

    with pytest.raises(HTTPException) as exc_info:
        _detect_file_type(b"not a valid file", "notes.txt", "text/plain")
    assert exc_info.value.status_code == 415


def test_upload_endpoint_fake_db_stores_dedupes_and_returns_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise POST /documents HTTP handling, storage layout, and dedupe without Postgres."""
    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path / "storage")
    org_id = uuid.uuid4()

    class FakeSession:
        def __init__(self) -> None:
            self.docs: list[Document] = []

        def scalar(self, stmt):  # type: ignore[no-untyped-def]
            sql = str(stmt)
            params = stmt.compile().params
            if "FROM organizations" in sql:
                return Organization(id=org_id, name="Fake Org")
            if "FROM documents" in sql:
                req_org = next((v for k, v in params.items() if "org_id" in k), None)
                req_sha = next((v for k, v in params.items() if "sha256" in k), None)
                for doc in self.docs:
                    if doc.org_id == req_org and doc.sha256 == req_sha:
                        return doc
            return None

        def add(self, obj: Document) -> None:
            if getattr(obj, "id", None) is None:
                obj.id = uuid.uuid4()
            if getattr(obj, "doc_type", None) is None:
                obj.doc_type = DocType.UNKNOWN
            if getattr(obj, "created_at", None) is None:
                obj.created_at = datetime.now(timezone.utc)
            self.docs.append(obj)

        def commit(self) -> None:
            pass

        def refresh(self, obj: Document) -> None:
            pass

        def rollback(self) -> None:
            pass

    fake_db = FakeSession()
    fake_user = User(
        id=uuid.uuid4(),
        org_id=org_id,
        email="fake@example.com",
        password_hash="x",
    )
    app.dependency_overrides[get_db] = lambda: fake_db
    app.dependency_overrides[get_current_user] = lambda: fake_user
    try:
        client = TestClient(app)
        img = _make_synthetic_invoice_image(width=800, height=500)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        png_bytes = buf.getvalue()

        r1 = client.post(
            "/documents",
            data={"org_id": str(org_id)},
            files={"file": ("receipt.png", png_bytes, "image/png")},
        )
        assert r1.status_code == 201
        d1 = r1.json()
        assert d1["duplicate"] is False
        assert d1["status"] == "uploaded"
        assert d1["page_count"] == 1
        assert Path(d1["file_path"]).exists()
        assert Path(d1["preprocessed_pages"][0]).exists()

        # Duplicate upload returns existing document with HTTP 200
        r2 = client.post(
            "/documents",
            data={"org_id": str(org_id)},
            files={"file": ("receipt_again.png", png_bytes, "image/png")},
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["duplicate"] is True
        assert d2["id"] == d1["id"]
        assert d2["preprocessed_pages"] == d1["preprocessed_pages"]
    finally:
        app.dependency_overrides.clear()


@pytest.fixture(scope="module")
def db_migrated() -> None:
    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    cfg = Config(str(alembic_ini))
    cfg.set_main_option("sqlalchemy.url", settings.DATABASE_URL)
    command.upgrade(cfg, "head")


@pytest.fixture()
def temp_orgs(db_migrated: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path / "storage")
    with SessionLocal() as db:
        with db.begin():
            org_a = Organization(name=f"Upload Org A {uuid.uuid4()}")
            org_b = Organization(name=f"Upload Org B {uuid.uuid4()}")
            db.add_all([org_a, org_b])
            db.flush()
            user_a = User(
                org_id=org_a.id,
                email=f"u_a_{uuid.uuid4().hex[:8]}@example.com",
                password_hash=hash_password("pw"),
            )
            user_b = User(
                org_id=org_b.id,
                email=f"u_b_{uuid.uuid4().hex[:8]}@example.com",
                password_hash=hash_password("pw"),
            )
            db.add_all([user_a, user_b])
            db.flush()
            org_a_id, org_b_id = org_a.id, org_b.id
            tok_a = create_access_token(user_id=user_a.id, org_id=org_a.id, email=user_a.email)
            tok_b = create_access_token(user_id=user_b.id, org_id=org_b.id, email=user_b.email)

    try:
        yield org_a_id, org_b_id, tok_a, tok_b
    finally:
        with SessionLocal() as db:
            with db.begin():
                db.execute(delete(Document).where(Document.org_id.in_([org_a_id, org_b_id])))
                db.execute(delete(User).where(User.org_id.in_([org_a_id, org_b_id])))
                db.execute(delete(Organization).where(Organization.id.in_([org_a_id, org_b_id])))


def test_upload_image_dedupe_and_org_isolation(temp_orgs) -> None:
    org_a_id, org_b_id, tok_a, tok_b = temp_orgs
    client = TestClient(app)

    img = _make_synthetic_invoice_image(width=600, height=400)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    # 1. Initial upload to Org A
    resp1 = client.post(
        "/documents",
        headers={"Authorization": f"Bearer {tok_a}"},
        data={"include_ocr_variant": "true"},
        files={"file": ("sample_bill.png", png_bytes, "image/png")},
    )
    assert resp1.status_code == 201
    body1 = resp1.json()
    assert body1["duplicate"] is False
    assert body1["status"] == DocStatus.UPLOADED.value
    assert body1["page_count"] == 1
    assert len(body1["preprocessed_pages"]) == 1
    assert len(body1["ocr_pages"]) == 1
    assert Path(body1["file_path"]).exists()
    assert Path(body1["preprocessed_pages"][0]).exists()
    assert str(org_a_id) in body1["file_path"]
    assert body1["sha256"] in body1["file_path"]

    # 2. Duplicate upload to Org A returns existing document
    resp2 = client.post(
        "/documents",
        headers={"Authorization": f"Bearer {tok_a}"},
        files={"file": ("sample_bill_copy.png", png_bytes, "image/png")},
    )
    assert resp2.status_code == 200
    body2 = resp2.json()
    assert body2["duplicate"] is True
    assert body2["id"] == body1["id"]
    assert len(body2["preprocessed_pages"]) == 1

    # 3. Same file uploaded to Org B is NOT treated as duplicate
    resp3 = client.post(
        "/documents",
        headers={"Authorization": f"Bearer {tok_b}"},
        files={"file": ("sample_bill.png", png_bytes, "image/png")},
    )
    assert resp3.status_code == 201
    body3 = resp3.json()
    assert body3["duplicate"] is False
    assert body3["id"] != body1["id"]

    with SessionLocal() as db:
        docs_a = db.scalars(select(Document).where(Document.org_id == org_a_id)).all()
        docs_b = db.scalars(select(Document).where(Document.org_id == org_b_id)).all()
        assert len(docs_a) == 1
        assert len(docs_b) == 1


def test_upload_pdf_and_limits(temp_orgs) -> None:
    _, _, tok_a, _ = temp_orgs
    client = TestClient(app)
    headers = {"Authorization": f"Bearer {tok_a}"}

    pdf_bytes = _make_synthetic_pdf_bytes(4)
    resp = client.post(
        "/documents",
        headers=headers,
        files={"file": ("four_page_statement.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["page_count"] == 4
    assert len(body["preprocessed_pages"]) == 4
    assert len(body["llm_page_batches"]) == 4
    assert all(len(batch) == 1 for batch in body["llm_page_batches"])

    # Reject unsupported file type
    bad_type = client.post(
        "/documents",
        headers=headers,
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad_type.status_code == 415

    # Reject > 15 MB upload
    oversized = b"%PDF-" + (b"0" * (MAX_UPLOAD_BYTES + 10))
    too_large = client.post(
        "/documents",
        headers=headers,
        files={"file": ("huge.pdf", oversized, "application/pdf")},
    )
    assert too_large.status_code == 413
