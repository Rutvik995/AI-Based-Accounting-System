from __future__ import annotations

import uuid
from dataclasses import dataclass
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.orm import Session, aliased

from app.models.entities import (
    Account,
    JournalEntry,
    JournalLine,
    MemoryExample,
    Transaction,
)
from app.models.enums import TxnDirection
from app.services.embeddings import (
    EmbeddingService,
    build_memory_text,
    get_embedding_service,
)


@dataclass(frozen=True)
class SimilarExample:
    example: MemoryExample
    similarity: float
    debit_account_code: str | None
    debit_account_name: str | None
    credit_account_code: str | None
    credit_account_name: str | None


def _coerce_direction(direction: TxnDirection | str) -> TxnDirection:
    if isinstance(direction, TxnDirection):
        return direction
    return TxnDirection(direction.strip().lower())


def add_example(
    db: Session,
    org_id: uuid.UUID,
    *,
    counterparty: str | None,
    description: str | None,
    direction: TxnDirection | str,
    debit_account_id: uuid.UUID,
    credit_account_id: uuid.UUID,
    amount: Decimal | None = None,
    category: str | None = None,
    source_transaction_id: uuid.UUID | None = None,
    embedder: EmbeddingService | None = None,
) -> MemoryExample:
    """Store an approved accounting example and its normalized embedding in memory_examples."""
    if amount is not None and (isinstance(amount, bool) or not isinstance(amount, Decimal)):
        raise TypeError(f"amount must be Decimal or None, got {type(amount).__name__}")

    # Multi-tenant isolation: verify accounts and source transaction belong to org_id
    accounts = db.scalars(
        select(Account).where(
            Account.org_id == org_id,
            Account.id.in_([debit_account_id, credit_account_id]),
        )
    ).all()
    found_ids = {acc.id for acc in accounts}
    if debit_account_id not in found_ids or credit_account_id not in found_ids:
        raise ValueError("Debit and credit accounts must belong to the target organization")

    if source_transaction_id is not None:
        src_txn = db.scalar(
            select(Transaction).where(
                Transaction.id == source_transaction_id,
                Transaction.org_id == org_id,
            )
        )
        if src_txn is None:
            raise ValueError(
                f"source_transaction_id {source_transaction_id} does not belong to organization {org_id}"
            )

    norm_dir = _coerce_direction(direction)
    text = build_memory_text(
        counterparty=counterparty,
        description=description,
        direction=norm_dir,
    )
    emb_svc = embedder or get_embedding_service()
    vector = emb_svc.embed_text(text)

    record = MemoryExample(
        org_id=org_id,
        source_transaction_id=source_transaction_id,
        counterparty=counterparty,
        description=description,
        direction=norm_dir,
        amount=amount,
        category=category,
        debit_account_id=debit_account_id,
        credit_account_id=credit_account_id,
        embedding=vector,
    )
    db.add(record)
    db.flush()
    return record


def add_example_from_transaction(
    db: Session,
    transaction: Transaction,
    *,
    embedder: EmbeddingService | None = None,
) -> MemoryExample:
    """Derive primary debit/credit accounts from a posted Transaction and store in memory_examples."""
    entry = db.scalar(
        select(JournalEntry).where(
            JournalEntry.transaction_id == transaction.id,
            JournalEntry.org_id == transaction.org_id,
        )
    )
    if entry is None:
        raise ValueError(f"Transaction {transaction.id} has no journal entry")

    lines = db.scalars(
        select(JournalLine).where(JournalLine.journal_entry_id == entry.id)
    ).all()
    debit_lines = sorted((ln for ln in lines if ln.debit > 0), key=lambda x: x.debit, reverse=True)
    credit_lines = sorted((ln for ln in lines if ln.credit > 0), key=lambda x: x.credit, reverse=True)
    if not debit_lines or not credit_lines:
        raise ValueError(f"Transaction {transaction.id} does not have both debit and credit lines")

    return add_example(
        db,
        transaction.org_id,
        counterparty=transaction.counterparty,
        description=transaction.description,
        direction=transaction.direction,
        debit_account_id=debit_lines[0].account_id,
        credit_account_id=credit_lines[0].account_id,
        amount=transaction.amount,
        category=transaction.category,
        source_transaction_id=transaction.id,
        embedder=embedder,
    )


def search_similar(
    db: Session,
    org_id: uuid.UUID,
    query: str,
    *,
    k: int = 5,
    embedder: EmbeddingService | None = None,
) -> list[SimilarExample]:
    """Return top-k similar memory_examples for org_id ordered by cosine similarity."""
    if k <= 0:
        return []

    emb_svc = embedder or get_embedding_service()
    query_vec = emb_svc.embed_text(query)

    debit_acc = aliased(Account)
    credit_acc = aliased(Account)
    distance_expr = MemoryExample.embedding.cosine_distance(query_vec)

    stmt = (
        select(
            MemoryExample,
            distance_expr.label("distance"),
            debit_acc.code,
            debit_acc.name,
            credit_acc.code,
            credit_acc.name,
        )
        .outerjoin(debit_acc, MemoryExample.debit_account_id == debit_acc.id)
        .outerjoin(credit_acc, MemoryExample.credit_account_id == credit_acc.id)
        .where(MemoryExample.org_id == org_id)
        .order_by(distance_expr.asc())
        .limit(k)
    )

    rows = db.execute(stmt).all()
    results: list[SimilarExample] = []
    for example, distance, d_code, d_name, c_code, c_name in rows:
        sim = max(0.0, min(1.0, 1.0 - float(distance)))
        results.append(
            SimilarExample(
                example=example,
                similarity=sim,
                debit_account_code=d_code,
                debit_account_name=d_name,
                credit_account_code=c_code,
                credit_account_name=c_name,
            )
        )
    return results
