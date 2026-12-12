from __future__ import annotations

import hashlib
import re
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, UploadFile, status
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import get_db
from app.models.entities import Document, Organization, User
from app.models.enums import DocStatus
from app.schemas.documents import DocumentUploadResponse
from app.services.preprocess import (
    PreprocessingError,
    batch_pages_for_llm,
    preprocess_document,
)

router = APIRouter(prefix="/documents", tags=["documents"])

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
CHUNK_SIZE = 1024 * 1024  # 1 MB

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".pdf"}
ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "application/pdf",
    "application/octet-stream",  # allow sniffed magic bytes when client sends generic binary type
}


def _resolve_org_id(
    form_org_id: uuid.UUID | None,
    query_org_id: uuid.UUID | None,
    header_org_id: uuid.UUID | None,
) -> uuid.UUID:
    provided = {val for val in (form_org_id, query_org_id, header_org_id) if val is not None}
    if not provided:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="org_id is required (via form field, query parameter, or X-Org-Id header)",
        )
    if len(provided) > 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Conflicting org_id values provided",
        )
    return next(iter(provided))


def _detect_file_type(data: bytes, filename: str | None, content_type: str | None) -> tuple[str, str]:
    """Validate extension, content type, and magic bytes; return (mime_type, canonical_ext)."""
    ext = Path(filename or "").suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file extension {ext!r}. Allowed: PNG, JPG, PDF.",
        )

    norm_ct = (content_type or "").split(";")[0].strip().lower()
    if norm_ct and norm_ct not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported content type {norm_ct!r}. Allowed: PNG, JPG, PDF.",
        )

    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", ".jpg"
    if data.startswith(b"%PDF-"):
        return "application/pdf", ".pdf"

    raise HTTPException(
        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        detail="File content does not match PNG, JPG, or PDF format.",
    )


def _sanitize_filename(raw_name: str | None, fallback_ext: str) -> str:
    base = Path(raw_name or "").name
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", Path(base).stem).strip("._") or "document"
    ext = Path(base).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        ext = fallback_ext
    return f"{stem}{ext}"


async def _read_upload_with_limit(upload: UploadFile) -> tuple[bytes, str]:
    hasher = hashlib.sha256()
    chunks: list[bytes] = []
    total_bytes = 0

    while True:
        chunk = await upload.read(CHUNK_SIZE)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="File exceeds maximum allowed size of 15 MB.",
            )
        hasher.update(chunk)
        chunks.append(chunk)

    if total_bytes == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    return b"".join(chunks), hasher.hexdigest()


def _collect_existing_pages(doc: Document) -> tuple[list[Path], list[Path]]:
    pages_dir = Path(doc.file_path).parent / "pages"
    if not pages_dir.exists():
        return [], []
    all_jpgs = sorted(pages_dir.glob("page_*.jpg"))
    ocr_pages = [p for p in all_jpgs if p.stem.endswith("_ocr")]
    normal_pages = [p for p in all_jpgs if not p.stem.endswith("_ocr")]
    return normal_pages, ocr_pages


def _build_response(
    doc: Document,
    *,
    duplicate: bool,
    page_paths: list[Path],
    ocr_paths: list[Path],
) -> DocumentUploadResponse:
    batches = batch_pages_for_llm(page_paths)
    return DocumentUploadResponse(
        id=doc.id,
        org_id=doc.org_id,
        uploaded_by=doc.uploaded_by,
        file_path=doc.file_path,
        original_filename=doc.original_filename,
        mime_type=doc.mime_type,
        sha256=doc.sha256,
        page_count=doc.page_count,
        doc_type=doc.doc_type,
        status=doc.status,
        created_at=doc.created_at,
        duplicate=duplicate,
        preprocessed_pages=[str(p) for p in page_paths],
        ocr_pages=[str(p) for p in ocr_paths],
        llm_page_batches=[[str(p) for p in batch] for batch in batches],
    )


@router.post(
    "",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
    form_org_id: uuid.UUID | None = Form(default=None, alias="org_id"),
    query_org_id: uuid.UUID | None = Query(default=None, alias="org_id"),
    header_org_id: uuid.UUID | None = Header(default=None, alias="X-Org-Id"),
    uploaded_by: uuid.UUID | None = Form(default=None),
    include_ocr_variant: bool = Form(default=False),
    db: Session = Depends(get_db),
) -> JSONResponse | DocumentUploadResponse:
    """Upload a PNG/JPG/PDF document, deduplicate per org, store, and preprocess."""
    org_id = _resolve_org_id(form_org_id, query_org_id, header_org_id)

    org = db.scalar(select(Organization).where(Organization.id == org_id))
    if org is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Organization {org_id} not found.",
        )

    if uploaded_by is not None:
        uploader = db.scalar(
            select(User).where(User.id == uploaded_by, User.org_id == org_id)
        )
        if uploader is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"User {uploaded_by} does not belong to organization {org_id}.",
            )

    raw_bytes, sha256 = await _read_upload_with_limit(file)
    canonical_mime, canonical_ext = _detect_file_type(
        raw_bytes, file.filename, file.content_type
    )

    existing = db.scalar(
        select(Document).where(Document.org_id == org_id, Document.sha256 == sha256)
    )
    if existing is not None:
        page_paths, ocr_paths = _collect_existing_pages(existing)
        payload = _build_response(
            existing,
            duplicate=True,
            page_paths=page_paths,
            ocr_paths=ocr_paths,
        )
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=payload.model_dump(mode="json"),
        )

    safe_filename = _sanitize_filename(file.filename, canonical_ext)
    doc_dir = Path(settings.STORAGE_DIR) / str(org_id) / sha256
    doc_dir.mkdir(parents=True, exist_ok=True)
    original_path = doc_dir / safe_filename

    try:
        original_path.write_bytes(raw_bytes)
        preprocess_result = preprocess_document(
            original_path,
            output_dir=doc_dir / "pages",
            include_ocr_variant=include_ocr_variant,
        )

        doc = Document(
            org_id=org_id,
            uploaded_by=uploaded_by,
            file_path=str(original_path),
            original_filename=safe_filename,
            mime_type=canonical_mime,
            sha256=sha256,
            page_count=preprocess_result.page_count,
            status=DocStatus.UPLOADED,
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)
    except PreprocessingError as exc:
        db.rollback()
        shutil.rmtree(doc_dir, ignore_errors=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception:
        db.rollback()
        shutil.rmtree(doc_dir, ignore_errors=True)
        raise

    return _build_response(
        doc,
        duplicate=False,
        page_paths=preprocess_result.page_paths,
        ocr_paths=preprocess_result.ocr_page_paths,
    )
