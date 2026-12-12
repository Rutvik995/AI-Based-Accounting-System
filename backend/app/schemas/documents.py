from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.models.enums import DocStatus, DocType


class DocumentUploadResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    org_id: uuid.UUID
    uploaded_by: uuid.UUID | None = None
    file_path: str
    original_filename: str | None = None
    mime_type: str | None = None
    sha256: str
    page_count: int
    doc_type: DocType
    status: DocStatus
    created_at: datetime
    duplicate: bool
    preprocessed_pages: list[str]
    ocr_pages: list[str]
    llm_page_batches: list[list[str]]
