export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/+$/, "") || "http://127.0.0.1:8000";

const TOKEN_KEY = "ai_accounting_token";
const USER_KEY = "ai_accounting_user";

export type AccountType = "asset" | "liability" | "equity" | "income" | "expense";
export type DocType =
  | "invoice"
  | "receipt"
  | "cheque"
  | "bank_statement"
  | "expense_list"
  | "unknown";
export type DocStatus =
  | "uploaded"
  | "processing"
  | "needs_review"
  | "approved"
  | "rejected"
  | "failed";
export type TxnDirection = "received" | "sent";
export type TxnStatus = "draft" | "posted" | "void";

export interface AuthUser {
  user_id: string;
  org_id: string;
  email: string;
  name: string | null;
}

export interface TokenResponse extends AuthUser {
  access_token: string;
  token_type: string;
}

export interface DocumentUploadResponse {
  id: string;
  org_id: string;
  uploaded_by: string | null;
  file_path: string;
  original_filename: string | null;
  mime_type: string | null;
  sha256: string;
  page_count: number;
  doc_type: DocType;
  status: DocStatus;
  created_at: string;
  duplicate: boolean;
  preprocessed_pages: string[];
  ocr_pages: string[];
  llm_page_batches: string[][];
}

export interface DocumentProcessResponse {
  document_id: string;
  status: DocStatus;
  message: string;
}

export interface DocumentSummary {
  id: string;
  org_id: string;
  uploaded_by: string | null;
  original_filename: string | null;
  mime_type: string | null;
  sha256: string;
  page_count: number;
  doc_type: DocType;
  doc_type_confidence: string | null;
  overall_confidence: string | null;
  status: DocStatus;
  created_at: string;
}

export interface ValidationCheck {
  check: string;
  passed: boolean;
  detail: string;
}

export interface ExtractionDetail {
  id: string;
  version: number;
  fields: Record<string, unknown>;
  ocr_text: string | null;
  uncertain_fields: string[] | null;
  validation_results: ValidationCheck[] | null;
  overall_confidence: string | null;
  model_name: string | null;
  prompt_version: string | null;
  tokens_in: number | null;
  tokens_out: number | null;
  latency_ms: number | null;
  created_at: string;
}

export interface TraceEvent {
  id: number;
  node: string;
  status: string;
  input_summary: Record<string, unknown> | null;
  output_summary: Record<string, unknown> | null;
  tokens_in: number | null;
  tokens_out: number | null;
  duration_ms: number | null;
  error: string | null;
  created_at: string;
}

export interface DocumentJournalLine {
  account_id: string;
  account_code: string;
  account_name: string;
  debit: string;
  credit: string;
}

export interface DocumentMapping {
  transaction_id: string | null;
  transaction_status: TxnStatus | null;
  direction: TxnDirection | null;
  category: string | null;
  amount: string | null;
  counterparty: string | null;
  txn_date: string | null;
  reason: string | null;
  lines: DocumentJournalLine[];
}

export interface DocumentRowOut {
  transaction_id: string;
  row_index: number;
  txn_date: string;
  description: string | null;
  counterparty: string | null;
  direction: TxnDirection;
  amount: string;
  category: string | null;
  status: TxnStatus;
  is_duplicate: boolean;
  duplicate_detail: string | null;
  lines: DocumentJournalLine[];
}

export interface DocumentDetailResponse {
  id: string;
  org_id: string;
  uploaded_by: string | null;
  file_path: string;
  original_filename: string | null;
  mime_type: string | null;
  sha256: string;
  page_count: number;
  doc_type: DocType;
  doc_type_confidence: string | null;
  overall_confidence?: string | null;
  status: DocStatus;
  created_at: string;
  cheque_direction?: TxnDirection | null;
  extraction: ExtractionDetail | null;
  validation_results: ValidationCheck[];
  mapping: DocumentMapping | null;
  rows: DocumentRowOut[];
  trace_events: TraceEvent[];
}

export interface ApproveJournalLinePayload {
  account_id: string;
  debit: string;
  credit: string;
}

export interface DocumentApprovePayload {
  edited_fields?: Record<string, unknown>;
  lines?: ApproveJournalLinePayload[];
  txn_date?: string;
  description?: string;
  counterparty?: string;
  direction?: TxnDirection;
  amount?: string;
  category?: string;
  memo?: string;
}

export interface DocumentApproveResponse {
  document_id: string;
  status: DocStatus;
  transaction_id: string;
  corrections_saved: number;
  memory_example_id: string;
}

export interface DocumentRejectResponse {
  document_id: string;
  status: DocStatus;
  reason: string | null;
}

export interface AccountOut {
  id: string;
  org_id: string;
  code: string;
  name: string;
  type: AccountType;
  parent_id: string | null;
  is_active: boolean;
}

export interface AccountCreatePayload {
  code: string;
  name: string;
  type: AccountType;
  parent_id?: string | null;
}

export interface TransactionOut {
  id: string;
  org_id: string;
  document_id: string | null;
  extraction_id: string | null;
  txn_date: string;
  description: string | null;
  counterparty: string | null;
  direction: TxnDirection;
  amount: string;
  currency: string;
  category: string | null;
  status: TxnStatus;
  source: string;
  confidence: string | null;
  created_at: string;
}

export interface LedgerLineOut {
  line_id: string;
  journal_entry_id: string;
  transaction_id: string;
  entry_date: string;
  memo: string | null;
  counterparty: string | null;
  status: TxnStatus;
  debit: string;
  credit: string;
}

export interface AccountLedgerOut {
  account_id: string;
  code: string;
  name: string;
  type: AccountType;
  total_debit: string;
  total_credit: string;
  net_balance: string;
  lines: LedgerLineOut[];
}

export interface LedgerResponse {
  accounts: AccountLedgerOut[];
}

export interface MonthlySummaryRow {
  month: string;
  income: string;
  expense: string;
  net: string;
}

export interface CategorySummaryRow {
  category: string;
  direction: TxnDirection;
  total: string;
  count: number;
}

export interface TrialBalanceRow {
  account_id: string;
  code: string;
  name: string;
  type: AccountType;
  total_debit: string;
  total_credit: string;
  balance: string;
}

export interface ReportsSummaryResponse {
  by_month: MonthlySummaryRow[];
  by_category: CategorySummaryRow[];
  trial_balance: TrialBalanceRow[];
  grand_total_debit: string;
  grand_total_credit: string;
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export function getToken(): string | null {
  if (typeof window === "undefined") return null;
  return window.localStorage.getItem(TOKEN_KEY);
}

export function getAuthUser(): AuthUser | null {
  if (typeof window === "undefined") return null;
  const raw = window.localStorage.getItem(USER_KEY);
  if (!raw) return null;
  try {
    return JSON.parse(raw) as AuthUser;
  } catch {
    return null;
  }
}

export function setAuthSession(res: TokenResponse): void {
  if (typeof window === "undefined") return;
  window.localStorage.setItem(TOKEN_KEY, res.access_token);
  const user: AuthUser = {
    user_id: res.user_id,
    org_id: res.org_id,
    email: res.email,
    name: res.name,
  };
  window.localStorage.setItem(USER_KEY, JSON.stringify(user));
}

export function clearAuthSession(): void {
  if (typeof window === "undefined") return;
  window.localStorage.removeItem(TOKEN_KEY);
  window.localStorage.removeItem(USER_KEY);
}

let autoSessionInFlight: Promise<string> | null = null;

export async function ensureAutoSession(): Promise<string> {
  if (autoSessionInFlight) return autoSessionInFlight;
  autoSessionInFlight = (async () => {
    const resp = await fetch(`${API_BASE_URL}/auth/auto`, { method: "POST" });
    if (!resp.ok) {
      throw new ApiError(resp.status, `Unable to start workspace session (${resp.status})`);
    }
    const session = (await resp.json()) as TokenResponse;
    setAuthSession(session);
    return session.access_token;
  })().finally(() => {
    autoSessionInFlight = null;
  });
  return autoSessionInFlight;
}

async function apiFetch<T>(path: string, init: RequestInit = {}, allowRetry = true): Promise<T> {
  const isAuthEndpoint = path === "/auth/login" || path === "/auth/auto";
  let token = getToken();
  if (!token && !isAuthEndpoint) {
    token = await ensureAutoSession();
  }

  const headers = new Headers(init.headers || {});
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (!(init.body instanceof FormData) && !headers.has("Content-Type") && init.body) {
    headers.set("Content-Type", "application/json");
  }

  const resp = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers,
  });

  if (resp.status === 401 && !isAuthEndpoint && allowRetry) {
    clearAuthSession();
    await ensureAutoSession();
    return apiFetch<T>(path, init, false);
  }

  if (!resp.ok) {
    let detail = `Request failed (${resp.status})`;
    try {
      const errBody = await resp.json();
      if (typeof errBody?.detail === "string") {
        detail = errBody.detail;
      } else if (Array.isArray(errBody?.detail)) {
        detail = errBody.detail
          .map((item: { msg?: string }) => item.msg || JSON.stringify(item))
          .join("; ");
      }
    } catch {
      // ignore non-JSON error body
    }

    if (resp.status === 401 && path !== "/auth/login") {
      clearAuthSession();
    }
    throw new ApiError(resp.status, detail);
  }

  return (await resp.json()) as T;
}

export const api = {
  autoSession(): Promise<string> {
    return ensureAutoSession();
  },

  login(email: string, password: string): Promise<TokenResponse> {
    return apiFetch<TokenResponse>("/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    });
  },

  uploadDocument(
    file: File,
    includeOcrVariant = true,
    chequeDirection?: TxnDirection | ""
  ): Promise<DocumentUploadResponse> {
    const form = new FormData();
    form.append("file", file);
    form.append("include_ocr_variant", String(includeOcrVariant));
    if (chequeDirection) {
      form.append("cheque_direction", chequeDirection);
    }
    return apiFetch<DocumentUploadResponse>("/documents", {
      method: "POST",
      body: form,
    });
  },

  processDocument(
    documentId: string,
    chequeDirection?: TxnDirection | ""
  ): Promise<DocumentProcessResponse> {
    return apiFetch<DocumentProcessResponse>(`/documents/${documentId}/process`, {
      method: "POST",
      body: JSON.stringify(
        chequeDirection ? { cheque_direction: chequeDirection } : {}
      ),
    });
  },

  listDocuments(statusFilter?: DocStatus): Promise<DocumentSummary[]> {
    const qs = statusFilter ? `?status=${encodeURIComponent(statusFilter)}` : "";
    return apiFetch<DocumentSummary[]>(`/documents${qs}`);
  },

  getDocument(documentId: string): Promise<DocumentDetailResponse> {
    return apiFetch<DocumentDetailResponse>(`/documents/${documentId}`);
  },

  approveDocument(
    documentId: string,
    payload: DocumentApprovePayload
  ): Promise<DocumentApproveResponse> {
    return apiFetch<DocumentApproveResponse>(`/documents/${documentId}/approve`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  rejectDocument(documentId: string, reason?: string): Promise<DocumentRejectResponse> {
    return apiFetch<DocumentRejectResponse>(`/documents/${documentId}/reject`, {
      method: "POST",
      body: JSON.stringify({ reason: reason || null }),
    });
  },

  approveDocumentRow(
    documentId: string,
    transactionId: string,
    payload: DocumentApprovePayload
  ): Promise<DocumentApproveResponse> {
    return apiFetch<DocumentApproveResponse>(
      `/documents/${documentId}/rows/${transactionId}/approve`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    );
  },

  rejectDocumentRow(
    documentId: string,
    transactionId: string,
    reason?: string
  ): Promise<DocumentRejectResponse> {
    return apiFetch<DocumentRejectResponse>(
      `/documents/${documentId}/rows/${transactionId}/reject`,
      {
        method: "POST",
        body: JSON.stringify({ reason: reason || null }),
      }
    );
  },

  async fetchDocumentImageUrl(documentId: string, page = 1): Promise<string> {
    let token = getToken();
    if (!token) {
      token = await ensureAutoSession();
    }
    let resp = await fetch(`${API_BASE_URL}/documents/${documentId}/image?page=${page}`, {
      headers: { Authorization: `Bearer ${token}` },
    });
    if (resp.status === 401) {
      clearAuthSession();
      token = await ensureAutoSession();
      resp = await fetch(`${API_BASE_URL}/documents/${documentId}/image?page=${page}`, {
        headers: { Authorization: `Bearer ${token}` },
      });
    }
    if (!resp.ok) {
      throw new ApiError(resp.status, `Failed to load document image (${resp.status})`);
    }
    const blob = await resp.blob();
    return URL.createObjectURL(blob);
  },

  listAccounts(): Promise<AccountOut[]> {
    return apiFetch<AccountOut[]>("/accounts");
  },

  createAccount(payload: AccountCreatePayload): Promise<AccountOut> {
    return apiFetch<AccountOut>("/accounts", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  listTransactions(params?: {
    start_date?: string;
    end_date?: string;
    category?: string;
    direction?: TxnDirection | "";
    status?: TxnStatus | "";
  }): Promise<TransactionOut[]> {
    const search = new URLSearchParams();
    if (params?.start_date) search.set("start_date", params.start_date);
    if (params?.end_date) search.set("end_date", params.end_date);
    if (params?.category) search.set("category", params.category);
    if (params?.direction) search.set("direction", params.direction);
    if (params?.status) search.set("status", params.status);
    const qs = search.toString();
    return apiFetch<TransactionOut[]>(`/transactions${qs ? `?${qs}` : ""}`);
  },

  getLedger(params?: {
    account_id?: string;
    start_date?: string;
    end_date?: string;
    include_drafts?: boolean;
  }): Promise<LedgerResponse> {
    const search = new URLSearchParams();
    if (params?.account_id) search.set("account_id", params.account_id);
    if (params?.start_date) search.set("start_date", params.start_date);
    if (params?.end_date) search.set("end_date", params.end_date);
    if (params?.include_drafts) search.set("include_drafts", "true");
    const qs = search.toString();
    return apiFetch<LedgerResponse>(`/ledger${qs ? `?${qs}` : ""}`);
  },

  getReportsSummary(params?: {
    start_date?: string;
    end_date?: string;
  }): Promise<ReportsSummaryResponse> {
    const search = new URLSearchParams();
    if (params?.start_date) search.set("start_date", params.start_date);
    if (params?.end_date) search.set("end_date", params.end_date);
    const qs = search.toString();
    return apiFetch<ReportsSummaryResponse>(`/reports/summary${qs ? `?${qs}` : ""}`);
  },
};

export function formatINR(value: string | number | null | undefined): string {
  if (value === null || value === undefined || value === "") return "₹0.00";
  const num = typeof value === "number" ? value : Number(value);
  if (!Number.isFinite(num)) return String(value);
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(num);
}

/** Parse decimal string into integer paise for exact client-side balance checking. */
export function toPaise(value: string): number | null {
  const trimmed = value.trim();
  if (!trimmed) return 0;
  if (!/^\d+(\.\d{1,2})?$/.test(trimmed)) return null;
  const [whole, frac = ""] = trimmed.split(".");
  return Number(whole) * 100 + Number(frac.padEnd(2, "0"));
}
