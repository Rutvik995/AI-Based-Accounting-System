from __future__ import annotations

import hashlib
import json
import re
import shutil
import uuid
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Body,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.agents.graph import run_pipeline
from app.core.config import settings
from app.core.security import get_current_user
from app.db.session import get_db
from app.models.entities import (
    Account,
    AgentEvent,
    Correction,
    Document,
    Extraction,
    JournalEntry,
    JournalLine,
    Transaction,
    User,
)
from app.models.enums import DocStatus, DocType, TxnDirection, TxnStatus
from app.schemas.documents import (
    DocumentApproveRequest,
    DocumentApproveResponse,
    DocumentDetailResponse,
    DocumentJournalLineOut,
    DocumentMappingOut,
    DocumentProcessResponse,
    DocumentRejectRequest,
    DocumentRejectResponse,
    DocumentRowOut,
    DocumentSummary,
    DocumentUploadResponse,
    ExtractionDetailOut,
    ProcessDocumentRequest,
    TraceEventOut,
)
from app.services.ledger import LedgerValidationError, post_transaction
from app.services.memory import add_example_from_transaction
from app.services.preprocess import (
    PreprocessingError,
    batch_pages_for_llm,
    preprocess_document,
)
from app.services.tabular import TABULAR_EXTENSIONS, TabularParseError, read_tabular_dataframe
from app.validators.cross_check import validate_duplicate
from app.validators.types import parse_date_value

router = APIRouter(prefix="/documents", tags=["documents"])

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
CHUNK_SIZE = 1024 * 1024  # 1 MB

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".pdf", ".csv", ".xlsx"}
ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "application/pdf",
    "text/csv",
    "application/csv",
    "text/plain",
    "application/vnd.ms-excel",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/octet-stream",
}


def _resolve_authenticated_org_id(
    current_user: User,
    form_org_id: uuid.UUID | None,
    query_org_id: uuid.UUID | None,
    header_org_id: uuid.UUID | None,
) -> uuid.UUID:
    for candidate in (form_org_id, query_org_id, header_org_id):
        if candidate is not None and candidate != current_user.org_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Cross-organization access is forbidden.",
            )
    return current_user.org_id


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
    if ext == ".xlsx" and data.startswith(b"PK\x03\x04"):
        return (
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ".xlsx",
        )
    if ext == ".csv":
        return "text/csv", ".csv"

    raise HTTPException(
        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        detail="File content does not match PNG, JPG, PDF, CSV, or XLSX format.",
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


def _build_upload_response(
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


def _get_org_document(db: Session, document_id: uuid.UUID, org_id: uuid.UUID) -> Document:
    doc = db.scalar(
        select(Document).where(Document.id == document_id, Document.org_id == org_id)
    )
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found.",
        )
    return doc


def _collect_field_diffs(
    old_fields: dict[str, Any],
    edits: dict[str, Any],
    prefix: str = "",
) -> tuple[dict[str, Any], list[tuple[str, Any, Any]]]:
    """Deep-merge edited_fields into old_fields and collect (field_path, old, new) diffs."""
    merged = json.loads(json.dumps(old_fields, default=str))
    diffs: list[tuple[str, Any, Any]] = []
    safe_edits = json.loads(json.dumps(edits, default=str))

    for key, new_val in safe_edits.items():
        path = f"{prefix}.{key}" if prefix else key
        old_val = merged.get(key)
        if isinstance(new_val, dict) and isinstance(old_val, dict):
            sub_merged, sub_diffs = _collect_field_diffs(old_val, new_val, prefix=path)
            merged[key] = sub_merged
            diffs.extend(sub_diffs)
        else:
            if old_val != new_val:
                diffs.append((path, old_val, new_val))
            merged[key] = new_val

    return merged, diffs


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
    include_ocr_variant: bool = Form(default=False),
    cheque_direction: TxnDirection | None = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> JSONResponse | DocumentUploadResponse:
    """Upload a PNG/JPG/PDF/CSV/XLSX document, deduplicate per org, store, and preprocess."""
    org_id = _resolve_authenticated_org_id(
        current_user, form_org_id, query_org_id, header_org_id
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
        payload = _build_upload_response(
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
        if canonical_ext in TABULAR_EXTENSIONS:
            read_tabular_dataframe(original_path)
            page_count = 1
            page_paths: list[Path] = []
            ocr_paths: list[Path] = []
        else:
            preprocess_result = preprocess_document(
                original_path,
                output_dir=doc_dir / "pages",
                include_ocr_variant=include_ocr_variant,
            )
            page_count = preprocess_result.page_count
            page_paths = preprocess_result.page_paths
            ocr_paths = preprocess_result.ocr_page_paths

        doc = Document(
            org_id=org_id,
            uploaded_by=current_user.id,
            file_path=str(original_path),
            original_filename=safe_filename,
            mime_type=canonical_mime,
            sha256=sha256,
            page_count=page_count,
            status=DocStatus.UPLOADED,
        )
        db.add(doc)
        if cheque_direction is not None:
            db.flush()
            db.add(
                AgentEvent(
                    document_id=doc.id,
                    node="upload_metadata",
                    status="ok",
                    input_summary={"cheque_direction": cheque_direction.value},
                )
            )
        db.commit()
        db.refresh(doc)
    except (PreprocessingError, TabularParseError) as exc:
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

    return _build_upload_response(
        doc,
        duplicate=False,
        page_paths=page_paths,
        ocr_paths=ocr_paths,
    )


@router.post(
    "/{document_id}/process",
    response_model=DocumentProcessResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def process_document(
    document_id: uuid.UUID,
    background_tasks: BackgroundTasks,
    body: ProcessDocumentRequest | None = Body(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentProcessResponse:
    """Queue the LangGraph accounting pipeline as a background task."""
    doc = _get_org_document(db, document_id, current_user.org_id)
    if doc.status == DocStatus.APPROVED:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document is already approved.",
        )

    doc.status = DocStatus.PROCESSING
    db.commit()

    cfg = (body or ProcessDocumentRequest()).model_dump()
    background_tasks.add_task(run_pipeline, doc.id, cfg)

    return DocumentProcessResponse(
        document_id=doc.id,
        status=doc.status,
        message="Pipeline queued in background.",
    )


@router.get("", response_model=list[DocumentSummary])
def list_documents(
    status_filter: DocStatus | None = Query(default=None, alias="status"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[DocumentSummary]:
    """List documents for the authenticated user's organization."""
    stmt = select(Document).where(Document.org_id == current_user.org_id)
    if status_filter is not None:
        stmt = stmt.where(Document.status == status_filter)
    stmt = stmt.order_by(Document.created_at.desc())
    docs = db.scalars(stmt).all()
    if not docs:
        return []

    doc_ids = [d.id for d in docs]
    latest_subq = (
        select(
            Extraction.document_id,
            func.max(Extraction.version).label("max_ver"),
        )
        .where(Extraction.document_id.in_(doc_ids))
        .group_by(Extraction.document_id)
        .subquery()
    )
    latest_exts = db.scalars(
        select(Extraction).join(
            latest_subq,
            (Extraction.document_id == latest_subq.c.document_id)
            & (Extraction.version == latest_subq.c.max_ver),
        )
    ).all()
    conf_by_doc = {ext.document_id: ext.overall_confidence for ext in latest_exts}

    summaries: list[DocumentSummary] = []
    for d in docs:
        summary = DocumentSummary.model_validate(d)
        summary.overall_confidence = conf_by_doc.get(d.id)
        summaries.append(summary)
    return summaries


@router.get("/{document_id}/image")
def get_document_image(
    document_id: uuid.UUID,
    page: int = Query(default=1, ge=1),
    raw: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> FileResponse:
    """Serve a preprocessed page image (or raw upload if non-PDF) for the org's document."""
    doc = _get_org_document(db, document_id, current_user.org_id)
    if not raw:
        pages, _ = _collect_existing_pages(doc)
        if pages:
            if page > len(pages):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Page {page} not found (document has {len(pages)} pages).",
                )
            target = pages[page - 1]
            return FileResponse(path=target, media_type="image/jpeg")

    src = Path(doc.file_path)
    if not src.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document file is missing from storage.",
        )
    return FileResponse(path=src, media_type=doc.mime_type or "application/octet-stream")


@router.get("/{document_id}", response_model=DocumentDetailResponse)
def get_document_detail(
    document_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentDetailResponse:
    """Return document metadata, latest extraction, validation results, mapping, and trace."""
    doc = _get_org_document(db, document_id, current_user.org_id)

    latest_ext = db.scalar(
        select(Extraction)
        .where(Extraction.document_id == doc.id)
        .order_by(Extraction.version.desc())
    )
    events = db.scalars(
        select(AgentEvent)
        .where(AgentEvent.document_id == doc.id)
        .order_by(AgentEvent.id.asc())
    ).all()

    txns = db.scalars(
        select(Transaction)
        .where(Transaction.document_id == doc.id, Transaction.org_id == current_user.org_id)
        .order_by(Transaction.created_at.asc())
    ).all()

    def _load_txn_lines(target_txn: Transaction) -> tuple[JournalEntry | None, list[DocumentJournalLineOut]]:
        entry = db.scalar(
            select(JournalEntry).where(
                JournalEntry.transaction_id == target_txn.id,
                JournalEntry.org_id == current_user.org_id,
            )
        )
        lines_out: list[DocumentJournalLineOut] = []
        if entry is not None:
            line_rows = db.execute(
                select(JournalLine, Account)
                .join(Account, JournalLine.account_id == Account.id)
                .where(
                    JournalLine.journal_entry_id == entry.id,
                    Account.org_id == current_user.org_id,
                )
            ).all()
            lines_out = [
                DocumentJournalLineOut(
                    account_id=acc.id,
                    account_code=acc.code,
                    account_name=acc.name,
                    debit=jl.debit,
                    credit=jl.credit,
                )
                for jl, acc in line_rows
            ]
        return entry, lines_out

    txn = txns[-1] if txns else None
    mapping_out: DocumentMappingOut | None = None
    map_event = next((e for e in reversed(events) if e.node == "map"), None)
    if txn is not None:
        entry, lines_out = _load_txn_lines(txn)
        mapping_out = DocumentMappingOut(
            transaction_id=txn.id,
            transaction_status=txn.status,
            direction=txn.direction,
            category=txn.category,
            amount=txn.amount,
            counterparty=txn.counterparty,
            txn_date=txn.txn_date,
            reason=entry.memo if entry else txn.description,
            lines=lines_out,
        )
    elif map_event is not None and map_event.output_summary:
        mapping_out = DocumentMappingOut(
            direction=map_event.output_summary.get("direction"),
            category=map_event.output_summary.get("category"),
            reason=map_event.error,
        )

    rows_out: list[DocumentRowOut] = []
    if len(txns) > 1 or doc.doc_type in (DocType.BANK_STATEMENT, DocType.EXPENSE_LIST):
        for idx, row_txn in enumerate(txns):
            row_entry, row_lines = _load_txn_lines(row_txn)
            row_idx = idx
            if row_entry and row_entry.memo and row_entry.memo.startswith("row:"):
                try:
                    row_idx = int(row_entry.memo.split("|", 1)[0].split(":", 1)[1].strip())
                except ValueError:
                    row_idx = idx
            dup_res = (
                validate_duplicate(
                    db,
                    current_user.org_id,
                    counterparty=row_txn.counterparty,
                    description=row_txn.description,
                    amount=row_txn.amount,
                    txn_date=row_txn.txn_date,
                    exclude_transaction_id=row_txn.id,
                )
                if row_txn.status == TxnStatus.DRAFT
                else {"passed": True, "detail": ""}
            )
            rows_out.append(
                DocumentRowOut(
                    transaction_id=row_txn.id,
                    row_index=row_idx,
                    txn_date=row_txn.txn_date,
                    description=row_txn.description,
                    counterparty=row_txn.counterparty,
                    direction=row_txn.direction,
                    amount=row_txn.amount,
                    category=row_txn.category,
                    status=row_txn.status,
                    is_duplicate=not dup_res["passed"],
                    duplicate_detail=None if dup_res["passed"] else dup_res["detail"],
                    lines=row_lines,
                )
            )
        rows_out.sort(key=lambda r: r.row_index)

    upload_meta = next((e for e in reversed(events) if e.node == "upload_metadata"), None)
    cheque_dir: TxnDirection | None = None
    if upload_meta and upload_meta.input_summary:
        raw_cd = upload_meta.input_summary.get("cheque_direction")
        if raw_cd in ("sent", "received"):
            cheque_dir = TxnDirection(raw_cd)

    validation_list = list(latest_ext.validation_results or []) if latest_ext else []

    return DocumentDetailResponse(
        id=doc.id,
        org_id=doc.org_id,
        uploaded_by=doc.uploaded_by,
        file_path=doc.file_path,
        original_filename=doc.original_filename,
        mime_type=doc.mime_type,
        sha256=doc.sha256,
        page_count=doc.page_count,
        doc_type=doc.doc_type,
        doc_type_confidence=doc.doc_type_confidence,
        overall_confidence=latest_ext.overall_confidence if latest_ext else None,
        status=doc.status,
        created_at=doc.created_at,
        cheque_direction=cheque_dir,
        extraction=ExtractionDetailOut.model_validate(latest_ext) if latest_ext else None,
        validation_results=validation_list,
        mapping=mapping_out,
        rows=rows_out,
        trace_events=[TraceEventOut.model_validate(ev) for ev in events],
    )


@router.post("/{document_id}/approve", response_model=DocumentApproveResponse)
def approve_document(
    document_id: uuid.UUID,
    body: DocumentApproveRequest | None = Body(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentApproveResponse:
    """Approve a document with optional edited fields/lines, record corrections, post, and learn."""
    payload = body or DocumentApproveRequest()
    doc = _get_org_document(db, document_id, current_user.org_id)

    if doc.status == DocStatus.APPROVED:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document is already approved.",
        )
    if doc.status == DocStatus.REJECTED:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Rejected document cannot be approved.",
        )

    latest_ext = db.scalar(
        select(Extraction)
        .where(Extraction.document_id == doc.id)
        .order_by(Extraction.version.desc())
    )

    corrections_saved = 0
    fields: dict[str, Any] = dict(latest_ext.fields or {}) if latest_ext else {}
    if payload.edited_fields:
        if latest_ext is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot edit extracted fields because no extraction exists for this document.",
            )
        merged_fields, diffs = _collect_field_diffs(fields, payload.edited_fields)
        for field_path, orig_val, new_val in diffs:
            db.add(
                Correction(
                    org_id=current_user.org_id,
                    extraction_id=latest_ext.id,
                    field_path=field_path,
                    original_value=orig_val,
                    corrected_value=new_val,
                    corrected_by=current_user.id,
                )
            )
            corrections_saved += 1
        latest_ext.fields = merged_fields
        fields = merged_fields

    draft_txn = db.scalar(
        select(Transaction)
        .where(
            Transaction.document_id == doc.id,
            Transaction.org_id == current_user.org_id,
            Transaction.status == TxnStatus.DRAFT,
        )
        .order_by(Transaction.created_at.desc())
    )

    line_dicts: list[dict[str, Any]] = []
    if payload.lines is not None:
        line_dicts = [
            {
                "account_id": ln.account_id,
                "debit": ln.debit,
                "credit": ln.credit,
            }
            for ln in payload.lines
        ]
    elif draft_txn is not None:
        draft_entry = db.scalar(
            select(JournalEntry).where(
                JournalEntry.transaction_id == draft_txn.id,
                JournalEntry.org_id == current_user.org_id,
            )
        )
        if draft_entry is not None:
            draft_lines = db.scalars(
                select(JournalLine).where(JournalLine.journal_entry_id == draft_entry.id)
            ).all()
            line_dicts = [
                {
                    "account_id": jl.account_id,
                    "debit": jl.debit,
                    "credit": jl.credit,
                }
                for jl in draft_lines
            ]

    if len(line_dicts) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least 2 balanced journal lines are required to approve this document.",
        )

    total_debits = sum((ln["debit"] for ln in line_dicts), Decimal("0.00"))
    raw_amount = payload.amount
    if raw_amount is None:
        if fields.get("total_amount") is not None:
            raw_amount = Decimal(str(fields["total_amount"]))
        elif fields.get("amount_in_figures") is not None:
            raw_amount = Decimal(str(fields["amount_in_figures"]))
        elif draft_txn is not None:
            raw_amount = draft_txn.amount
        else:
            raw_amount = total_debits

    raw_date = (
        payload.txn_date
        or parse_date_value(fields.get("invoice_date") or fields.get("cheque_date"))
        or (draft_txn.txn_date if draft_txn else date.today())
    )
    counterparty = (
        payload.counterparty
        or fields.get("vendor_name")
        or fields.get("payee_name")
        or (draft_txn.counterparty if draft_txn else None)
    )
    description = (
        payload.description
        or fields.get("description")
        or (draft_txn.description if draft_txn else None)
    )
    direction = payload.direction or (
        draft_txn.direction if draft_txn else TxnDirection.SENT
    )
    category = payload.category or (draft_txn.category if draft_txn else None)

    try:
        if draft_txn is not None:
            db.execute(
                delete(Transaction).where(
                    Transaction.id == draft_txn.id,
                    Transaction.org_id == current_user.org_id,
                )
            )
            db.flush()

        posted_txn = post_transaction(
            current_user.org_id,
            {
                "document_id": doc.id,
                "extraction_id": latest_ext.id if latest_ext else None,
                "txn_date": raw_date,
                "description": description,
                "counterparty": counterparty,
                "direction": direction,
                "amount": raw_amount,
                "currency": str(fields.get("currency") or "INR"),
                "category": category,
                "status": TxnStatus.POSTED,
                "source": "reviewed",
                "confidence": latest_ext.overall_confidence if latest_ext else None,
                "created_by": current_user.id,
                "approved_by": current_user.id,
                "memo": payload.memo or description,
            },
            line_dicts,
            db=db,
        )

        doc.status = DocStatus.APPROVED
        mem_example = add_example_from_transaction(db, posted_txn)
        db.add(
            AgentEvent(
                document_id=doc.id,
                node="human_approve",
                status="ok",
                output_summary={
                    "transaction_id": str(posted_txn.id),
                    "corrections_saved": corrections_saved,
                    "memory_example_id": str(mem_example.id),
                },
            )
        )
        db.commit()
    except LedgerValidationError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return DocumentApproveResponse(
        document_id=doc.id,
        status=doc.status,
        transaction_id=posted_txn.id,
        corrections_saved=corrections_saved,
        memory_example_id=mem_example.id,
    )


@router.post("/{document_id}/reject", response_model=DocumentRejectResponse)
def reject_document(
    document_id: uuid.UUID,
    body: DocumentRejectRequest | None = Body(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentRejectResponse:
    """Reject a document and void any associated draft transaction."""
    doc = _get_org_document(db, document_id, current_user.org_id)
    if doc.status == DocStatus.APPROVED:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Approved document cannot be rejected.",
        )

    reason = body.reason if body else None
    doc.status = DocStatus.REJECTED

    draft_txns = db.scalars(
        select(Transaction).where(
            Transaction.document_id == doc.id,
            Transaction.org_id == current_user.org_id,
            Transaction.status == TxnStatus.DRAFT,
        )
    ).all()
    for draft in draft_txns:
        draft.status = TxnStatus.VOID

    db.add(
        AgentEvent(
            document_id=doc.id,
            node="human_reject",
            status="ok",
            output_summary={"reason": reason},
        )
    )
    db.commit()

    return DocumentRejectResponse(
        document_id=doc.id,
        status=doc.status,
        reason=reason,
    )


def _sync_multi_row_document_status(db: Session, doc: Document, org_id: uuid.UUID) -> None:
    txns = db.scalars(
        select(Transaction).where(
            Transaction.document_id == doc.id,
            Transaction.org_id == org_id,
        )
    ).all()
    if any(t.status == TxnStatus.DRAFT for t in txns):
        return
    if any(t.status == TxnStatus.POSTED for t in txns):
        doc.status = DocStatus.APPROVED
    else:
        doc.status = DocStatus.REJECTED


@router.post(
    "/{document_id}/rows/{transaction_id}/approve",
    response_model=DocumentApproveResponse,
)
def approve_document_row(
    document_id: uuid.UUID,
    transaction_id: uuid.UUID,
    body: DocumentApproveRequest | None = Body(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentApproveResponse:
    """Approve and post a single row transaction from a multi-row document."""
    payload = body or DocumentApproveRequest()
    doc = _get_org_document(db, document_id, current_user.org_id)
    row_txn = db.scalar(
        select(Transaction).where(
            Transaction.id == transaction_id,
            Transaction.document_id == doc.id,
            Transaction.org_id == current_user.org_id,
        )
    )
    if row_txn is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Row transaction {transaction_id} not found for document {document_id}.",
        )
    if row_txn.status == TxnStatus.POSTED:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Row transaction is already posted.",
        )

    row_entry = db.scalar(
        select(JournalEntry).where(
            JournalEntry.transaction_id == row_txn.id,
            JournalEntry.org_id == current_user.org_id,
        )
    )
    orig_memo = row_entry.memo if row_entry is not None else None
    row_prefix = ""
    if orig_memo and orig_memo.startswith("row:"):
        row_prefix = orig_memo.split("|", 1)[0].strip() + " | "

    line_dicts: list[dict[str, Any]] = []
    if payload.lines is not None:
        line_dicts = [
            {"account_id": ln.account_id, "debit": ln.debit, "credit": ln.credit}
            for ln in payload.lines
        ]
    elif row_entry is not None:
        existing_lines = db.scalars(
            select(JournalLine).where(JournalLine.journal_entry_id == row_entry.id)
        ).all()
        line_dicts = [
            {"account_id": jl.account_id, "debit": jl.debit, "credit": jl.credit}
            for jl in existing_lines
        ]

    if len(line_dicts) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least 2 balanced journal lines are required to approve a row.",
        )

    try:
        txn_date = payload.txn_date or row_txn.txn_date
        description = payload.description if payload.description is not None else row_txn.description
        counterparty = payload.counterparty if payload.counterparty is not None else row_txn.counterparty
        direction = payload.direction or row_txn.direction
        amount = payload.amount if payload.amount is not None else row_txn.amount
        category = payload.category if payload.category is not None else row_txn.category
        extraction_id = row_txn.extraction_id
        memo_base = payload.memo or description or ""
        memo = (
            memo_base
            if memo_base.startswith("row:")
            else f"{row_prefix}{memo_base}".strip(" |")
        ) or None

        db.execute(
            delete(Transaction).where(
                Transaction.id == row_txn.id,
                Transaction.org_id == current_user.org_id,
            )
        )
        db.flush()

        posted_txn = post_transaction(
            current_user.org_id,
            {
                "document_id": doc.id,
                "extraction_id": extraction_id,
                "txn_date": txn_date,
                "description": description,
                "counterparty": counterparty,
                "direction": direction,
                "amount": amount,
                "currency": row_txn.currency,
                "category": category,
                "status": TxnStatus.POSTED,
                "source": "reviewed",
                "confidence": row_txn.confidence,
                "created_by": current_user.id,
                "approved_by": current_user.id,
                "memo": memo,
            },
            line_dicts,
            db=db,
        )
        mem_example = add_example_from_transaction(db, posted_txn)
        _sync_multi_row_document_status(db, doc, current_user.org_id)
        db.add(
            AgentEvent(
                document_id=doc.id,
                node="human_approve_row",
                status="ok",
                output_summary={
                    "transaction_id": str(posted_txn.id),
                    "memory_example_id": str(mem_example.id),
                },
            )
        )
        db.commit()
    except LedgerValidationError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return DocumentApproveResponse(
        document_id=doc.id,
        status=doc.status,
        transaction_id=posted_txn.id,
        corrections_saved=0,
        memory_example_id=mem_example.id,
    )


@router.post(
    "/{document_id}/rows/{transaction_id}/reject",
    response_model=DocumentRejectResponse,
)
def reject_document_row(
    document_id: uuid.UUID,
    transaction_id: uuid.UUID,
    body: DocumentRejectRequest | None = Body(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentRejectResponse:
    """Void a single draft row transaction (e.g. duplicate or unwanted row)."""
    doc = _get_org_document(db, document_id, current_user.org_id)
    row_txn = db.scalar(
        select(Transaction).where(
            Transaction.id == transaction_id,
            Transaction.document_id == doc.id,
            Transaction.org_id == current_user.org_id,
        )
    )
    if row_txn is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Row transaction {transaction_id} not found for document {document_id}.",
        )
    if row_txn.status == TxnStatus.POSTED:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Already posted row transaction cannot be voided via row reject.",
        )

    reason = body.reason if body else None
    row_txn.status = TxnStatus.VOID
    _sync_multi_row_document_status(db, doc, current_user.org_id)
    db.add(
        AgentEvent(
            document_id=doc.id,
            node="human_reject_row",
            status="ok",
            output_summary={"transaction_id": str(row_txn.id), "reason": reason},
        )
    )
    db.commit()
    return DocumentRejectResponse(document_id=doc.id, status=doc.status, reason=reason)
