from enum import Enum


class AccountType(str, Enum):
    ASSET = "asset"
    LIABILITY = "liability"
    EQUITY = "equity"
    INCOME = "income"
    EXPENSE = "expense"


class DocType(str, Enum):
    INVOICE = "invoice"
    RECEIPT = "receipt"
    CHEQUE = "cheque"
    BANK_STATEMENT = "bank_statement"
    EXPENSE_LIST = "expense_list"
    UNKNOWN = "unknown"


class DocStatus(str, Enum):
    UPLOADED = "uploaded"
    PROCESSING = "processing"
    NEEDS_REVIEW = "needs_review"
    APPROVED = "approved"
    REJECTED = "rejected"
    FAILED = "failed"


class TxnDirection(str, Enum):
    RECEIVED = "received"
    SENT = "sent"


class TxnStatus(str, Enum):
    DRAFT = "draft"
    POSTED = "posted"
    VOID = "void"
