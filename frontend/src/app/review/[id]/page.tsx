"use client";

import { useParams, useRouter } from "next/navigation";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  FileSpreadsheet,
  Plus,
  RotateCcw,
  Trash2,
  XCircle,
  ZoomIn,
  ZoomOut,
} from "lucide-react";

import { AppShell } from "@/components/AppShell";
import {
  AccountOut,
  api,
  ApiError,
  DocumentDetailResponse,
  DocumentRowOut,
  formatINR,
  toPaise,
  TxnDirection,
  ValidationCheck,
} from "@/lib/api";

interface RowEditState {
  debitAccountId: string;
  creditAccountId: string;
  category: string;
}

interface EditableLine {
  key: string;
  account_id: string;
  debit: string;
  credit: string;
}

function collectFieldFlags(
  uncertainFields: string[] | null | undefined,
  validations: ValidationCheck[]
): Record<string, string[]> {
  const flags: Record<string, string[]> = {};
  const addFlag = (field: string, reason: string) => {
    if (!flags[field]) flags[field] = [];
    if (!flags[field].includes(reason)) flags[field].push(reason);
  };

  for (const field of uncertainFields || []) {
    addFlag(field, "Uncertain / low legibility");
  }

  for (const v of validations) {
    if (v.passed) continue;
    if (v.check === "totals") {
      ["subtotal", "total_tax", "total_amount"].forEach((f) =>
        addFlag(f, `Totals check failed: ${v.detail}`)
      );
    } else if (v.check === "tax_split") {
      ["cgst", "sgst", "igst", "total_tax"].forEach((f) =>
        addFlag(f, `Tax split failed: ${v.detail}`)
      );
    } else if (v.check === "date_valid" || v.check === "cheque_validity") {
      ["invoice_date", "cheque_date"].forEach((f) =>
        addFlag(f, `Date validation failed: ${v.detail}`)
      );
    } else if (v.check === "gstin" || v.check === "buyer_gstin") {
      addFlag(v.check === "gstin" ? "vendor_gstin" : "buyer_gstin", v.detail);
    } else if (v.check === "cheque_amount_match") {
      ["amount_in_figures", "amount_in_words"].forEach((f) =>
        addFlag(f, v.detail)
      );
    } else if (v.check === "ocr_agreement") {
      const prefix = v.detail.split("(checked:")[0];
      for (const candidate of [
        "total_amount",
        "invoice_date",
        "invoice_number",
        "cheque_date",
        "cheque_number",
      ]) {
        if (prefix.includes(candidate)) {
          addFlag(candidate, "Disagrees with OCR");
        }
      }
    }
  }
  return flags;
}

export default function DocumentReviewPage() {
  const params = useParams<{ id: string }>();
  const router = useRouter();
  const docId = params.id;

  const [doc, setDoc] = useState<DocumentDetailResponse | null>(null);
  const [accounts, setAccounts] = useState<AccountOut[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Image zoom & paging
  const [page, setPage] = useState(1);
  const [zoom, setZoom] = useState(100);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [imageError, setImageError] = useState<string | null>(null);

  // Editable extraction fields (scalar fields)
  const [editedScalars, setEditedScalars] = useState<Record<string, string>>({});
  // Editable transaction metadata + journal lines
  const [direction, setDirection] = useState<TxnDirection>("sent");
  const [category, setCategory] = useState("");
  const [counterparty, setCounterparty] = useState("");
  const [txnDate, setTxnDate] = useState("");
  const [lines, setLines] = useState<EditableLine[]>([]);

  // Trace & submission state
  const [traceOpen, setTraceOpen] = useState(false);
  const [rejectReason, setRejectReason] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [rowBusyId, setRowBusyId] = useState<string | null>(null);
  const [rowEdits, setRowEdits] = useState<Record<string, RowEditState>>({});
  const [actionMessage, setActionMessage] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [detail, accts] = await Promise.all([
        api.getDocument(docId),
        api.listAccounts(),
      ]);
      setDoc(detail);
      setAccounts(accts);

      const rawFields = detail.extraction?.fields || {};
      const scalars: Record<string, string> = {};
      for (const [k, v] of Object.entries(rawFields)) {
        if (k === "uncertain_fields" || Array.isArray(v) || (v && typeof v === "object")) {
          continue;
        }
        scalars[k] = v === null || v === undefined ? "" : String(v);
      }
      setEditedScalars(scalars);

      setDirection(detail.mapping?.direction || "sent");
      setCategory(detail.mapping?.category || "");
      setCounterparty(
        detail.mapping?.counterparty ||
          String(rawFields.vendor_name || rawFields.payee_name || "")
      );
      setTxnDate(
        detail.mapping?.txn_date ||
          String(rawFields.invoice_date || rawFields.cheque_date || "")
      );

      if (detail.mapping && detail.mapping.lines.length > 0) {
        setLines(
          detail.mapping.lines.map((ln, idx) => ({
            key: `line-${idx}`,
            account_id: ln.account_id,
            debit: ln.debit,
            credit: ln.credit,
          }))
        );
      } else {
        setLines([
          { key: "line-0", account_id: accts[0]?.id || "", debit: "0.00", credit: "0.00" },
          { key: "line-1", account_id: accts[1]?.id || "", debit: "0.00", credit: "0.00" },
        ]);
      }

      const nextRowEdits: Record<string, RowEditState> = {};
      for (const r of detail.rows || []) {
        const debitLine = r.lines.find((l) => Number(l.debit) > 0);
        const creditLine = r.lines.find((l) => Number(l.credit) > 0);
        nextRowEdits[r.transaction_id] = {
          debitAccountId: debitLine?.account_id || accts[0]?.id || "",
          creditAccountId: creditLine?.account_id || accts[1]?.id || "",
          category: r.category || "",
        };
      }
      setRowEdits(nextRowEdits);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load document.");
    } finally {
      setLoading(false);
    }
  }, [docId]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const isTabularDoc =
    doc?.mime_type === "text/csv" ||
    doc?.mime_type === "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";

  useEffect(() => {
    if (!doc) return;
    if (isTabularDoc) {
      setImageUrl(null);
      setImageError(null);
      return;
    }
    let activeUrl: string | null = null;
    let cancelled = false;
    setImageError(null);
    api
      .fetchDocumentImageUrl(docId, page)
      .then((url) => {
        if (cancelled) {
          URL.revokeObjectURL(url);
          return;
        }
        activeUrl = url;
        setImageUrl(url);
      })
      .catch((err) => {
        if (!cancelled) {
          setImageError(err instanceof ApiError ? err.message : "Unable to load image.");
        }
      });
    return () => {
      cancelled = true;
      if (activeUrl) URL.revokeObjectURL(activeUrl);
    };
  }, [doc, docId, isTabularDoc, page]);

  const fieldFlags = useMemo(() => {
    if (!doc) return {};
    return collectFieldFlags(doc.extraction?.uncertain_fields, doc.validation_results);
  }, [doc]);

  const balanceState = useMemo(() => {
    let debitPaise = 0;
    let creditPaise = 0;
    let validFormat = true;
    let allAccountsPicked = lines.length >= 2;
    let allOneSided = true;

    for (const ln of lines) {
      if (!ln.account_id) allAccountsPicked = false;
      const d = toPaise(ln.debit);
      const c = toPaise(ln.credit);
      if (d === null || c === null) {
        validFormat = false;
        continue;
      }
      if ((d > 0 && c > 0) || (d === 0 && c === 0)) {
        allOneSided = false;
      }
      debitPaise += d;
      creditPaise += c;
    }

    const balanced =
      validFormat &&
      allAccountsPicked &&
      allOneSided &&
      debitPaise > 0 &&
      debitPaise === creditPaise;

    return {
      debitPaise,
      creditPaise,
      diffPaise: debitPaise - creditPaise,
      validFormat,
      allAccountsPicked,
      allOneSided,
      balanced,
    };
  }, [lines]);

  function addLine() {
    setLines((prev) => [
      ...prev,
      {
        key: `line-${Date.now()}-${prev.length}`,
        account_id: accounts[0]?.id || "",
        debit: "0.00",
        credit: "0.00",
      },
    ]);
  }

  function removeLine(key: string) {
    setLines((prev) => prev.filter((ln) => ln.key !== key));
  }

  function updateLine(key: string, patch: Partial<EditableLine>) {
    setLines((prev) =>
      prev.map((ln) => {
        if (ln.key !== key) return ln;
        const updated = { ...ln, ...patch };
        if (patch.debit !== undefined && Number(patch.debit) > 0) {
          updated.credit = "0.00";
        } else if (patch.credit !== undefined && Number(patch.credit) > 0) {
          updated.debit = "0.00";
        }
        return updated;
      })
    );
  }

  async function handleApprove() {
    if (!doc || !balanceState.balanced) return;
    setSubmitting(true);
    setError(null);
    setActionMessage(null);
    try {
      const origFields = doc.extraction?.fields || {};
      const editedFieldsPayload: Record<string, unknown> = {};
      for (const [k, strVal] of Object.entries(editedScalars)) {
        const origStr =
          origFields[k] === null || origFields[k] === undefined ? "" : String(origFields[k]);
        if (strVal !== origStr) {
          editedFieldsPayload[k] = strVal === "" ? null : strVal;
        }
      }

      const res = await api.approveDocument(doc.id, {
        edited_fields:
          Object.keys(editedFieldsPayload).length > 0 ? editedFieldsPayload : undefined,
        lines: lines.map((ln) => ({
          account_id: ln.account_id,
          debit: ln.debit.trim() || "0.00",
          credit: ln.credit.trim() || "0.00",
        })),
        direction,
        category: category || undefined,
        counterparty: counterparty || undefined,
        txn_date: txnDate || undefined,
      });

      setActionMessage(
        `Approved and posted! Saved ${res.corrections_saved} correction(s) and updated retrieval memory.`
      );
      await loadData();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to approve document.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleReject() {
    if (!doc) return;
    setSubmitting(true);
    setError(null);
    try {
      await api.rejectDocument(doc.id, rejectReason || undefined);
      router.push("/review");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to reject document.");
      setSubmitting(false);
    }
  }

  async function handleApproveRow(row: DocumentRowOut) {
    if (!doc) return;
    const edit = rowEdits[row.transaction_id];
    if (!edit?.debitAccountId || !edit?.creditAccountId) {
      setError("Please select both a debit and credit account for the row.");
      return;
    }
    setRowBusyId(row.transaction_id);
    setError(null);
    setActionMessage(null);
    try {
      await api.approveDocumentRow(doc.id, row.transaction_id, {
        lines: [
          { account_id: edit.debitAccountId, debit: row.amount, credit: "0.00" },
          { account_id: edit.creditAccountId, debit: "0.00", credit: row.amount },
        ],
        direction: row.direction,
        category: edit.category || undefined,
        counterparty: row.counterparty || undefined,
        txn_date: row.txn_date,
      });
      setActionMessage(`Row #${row.row_index + 1} approved and posted to ledger.`);
      await loadData();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to approve row.");
    } finally {
      setRowBusyId(null);
    }
  }

  async function handleRejectRow(row: DocumentRowOut) {
    if (!doc) return;
    setRowBusyId(row.transaction_id);
    setError(null);
    setActionMessage(null);
    try {
      await api.rejectDocumentRow(
        doc.id,
        row.transaction_id,
        "Voided during statement/list review"
      );
      setActionMessage(`Row #${row.row_index + 1} marked as void.`);
      await loadData();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to void row.");
    } finally {
      setRowBusyId(null);
    }
  }

  if (loading) {
    return (
      <AppShell>
        <div className="p-10 text-center text-sm text-slate-500">
          Loading document review workspace...
        </div>
      </AppShell>
    );
  }

  if (!doc) {
    return (
      <AppShell>
        <div className="p-4 rounded-lg bg-red-50 border border-red-200 text-sm text-red-700">
          {error || "Document not found."}
        </div>
      </AppShell>
    );
  }

  const rawConf = doc.extraction?.overall_confidence ?? doc.doc_type_confidence;
  const confLabel = rawConf ? `${Math.round(Number(rawConf) * 100)}%` : "—";
  const lineItems = (doc.extraction?.fields?.line_items as Record<string, unknown>[] | undefined) || [];
  const statementRows = (doc.extraction?.fields?.rows as Record<string, unknown>[] | undefined) || [];
  const isFinalized = doc.status === "approved" || doc.status === "rejected";

  return (
    <AppShell>
      <div className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-xl font-semibold text-slate-900">
              {doc.original_filename || `Document ${doc.id.slice(0, 8)}`}
            </h1>
            <p className="text-xs text-slate-500 mt-0.5">
              Type: <span className="font-medium text-slate-700">{doc.doc_type}</span> •
              Confidence: <span className="font-mono font-medium text-slate-700">{confLabel}</span> •
              Status: <span className="font-medium text-slate-700">{doc.status}</span>
            </p>
          </div>
          <button
            type="button"
            onClick={() => router.push("/review")}
            className="px-3 py-1.5 rounded-lg border border-slate-200 bg-white text-xs font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
          >
            ← Back to Queue
          </button>
        </div>

        {error && (
          <div className="p-3 rounded-lg bg-red-50 border border-red-200 text-sm text-red-700">
            {error}
          </div>
        )}
        {actionMessage && (
          <div className="p-3 rounded-lg bg-emerald-50 border border-emerald-200 text-sm text-emerald-800">
            {actionMessage}
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          {/* LEFT: Document Image Viewer with Zoom */}
          <div className="lg:col-span-5 bg-white border border-slate-200 rounded-xl overflow-hidden sticky top-20">
            <div className="px-3 py-2.5 border-b border-slate-200 flex items-center justify-between gap-2 bg-slate-50">
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setZoom((z) => Math.max(50, z - 25))}
                  className="p-1.5 rounded border border-slate-200 bg-white hover:bg-slate-100 cursor-pointer"
                  title="Zoom out"
                >
                  <ZoomOut className="w-4 h-4" />
                </button>
                <span className="text-xs font-mono text-slate-700 w-12 text-center">
                  {zoom}%
                </span>
                <button
                  type="button"
                  onClick={() => setZoom((z) => Math.min(250, z + 25))}
                  className="p-1.5 rounded border border-slate-200 bg-white hover:bg-slate-100 cursor-pointer"
                  title="Zoom in"
                >
                  <ZoomIn className="w-4 h-4" />
                </button>
                <button
                  type="button"
                  onClick={() => setZoom(100)}
                  className="p-1.5 rounded border border-slate-200 bg-white hover:bg-slate-100 cursor-pointer"
                  title="Reset zoom"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                </button>
              </div>

              {doc.page_count > 1 && (
                <div className="flex items-center gap-1.5 text-xs">
                  <button
                    type="button"
                    disabled={page <= 1}
                    onClick={() => setPage((p) => Math.max(1, p - 1))}
                    className="px-2 py-1 rounded border border-slate-200 bg-white disabled:opacity-40 cursor-pointer"
                  >
                    Prev
                  </button>
                  <span className="text-slate-600">
                    {page} / {doc.page_count}
                  </span>
                  <button
                    type="button"
                    disabled={page >= doc.page_count}
                    onClick={() => setPage((p) => Math.min(doc.page_count, p + 1))}
                    className="px-2 py-1 rounded border border-slate-200 bg-white disabled:opacity-40 cursor-pointer"
                  >
                    Next
                  </button>
                </div>
              )}
            </div>

            <div className="h-[72vh] overflow-auto bg-slate-100 p-3 flex items-start justify-center">
              {isTabularDoc ? (
                <div className="mt-16 max-w-xs text-center space-y-2 p-6 bg-white rounded-xl border border-slate-200 shadow-sm">
                  <FileSpreadsheet className="w-10 h-10 text-emerald-600 mx-auto" />
                  <p className="text-sm font-semibold text-slate-900">
                    Spreadsheet Upload
                  </p>
                  <p className="text-xs text-slate-500">
                    {doc.original_filename || "Tabular file"} ({doc.mime_type})
                  </p>
                  <p className="text-xs text-slate-600">
                    Parsed {doc.rows.length || statementRows.length} transaction rows directly using pandas. Review and approve each row on the right.
                  </p>
                </div>
              ) : imageError ? (
                <p className="text-xs text-red-600 mt-8">{imageError}</p>
              ) : imageUrl ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={imageUrl}
                  alt={doc.original_filename || "Document page"}
                  style={{ width: `${zoom}%`, maxWidth: "none" }}
                  className="rounded shadow-sm bg-white"
                />
              ) : (
                <p className="text-xs text-slate-500 mt-8">Loading image...</p>
              )}
            </div>
          </div>

          {/* RIGHT: Extracted Fields, Validations, Journal Entry, Actions, Trace */}
          <div className="lg:col-span-7 space-y-5">
            {/* Extracted Fields */}
            <section className="bg-white border border-slate-200 rounded-xl p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-slate-900">
                  Extracted Fields
                </h2>
                <span className="text-xs text-slate-500">
                  Edited values are logged to corrections on approval
                </span>
              </div>

              {Object.keys(editedScalars).length === 0 ? (
                <p className="text-xs text-slate-500">
                  No scalar fields extracted yet.
                </p>
              ) : (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {Object.entries(editedScalars).map(([key, val]) => {
                    const reasons = fieldFlags[key] || [];
                    const flagged = reasons.length > 0;
                    return (
                      <div key={key}>
                        <div className="flex items-center justify-between gap-1 mb-1">
                          <label className="text-xs font-medium text-slate-700">
                            {key}
                          </label>
                          {flagged && (
                            <span
                              title={reasons.join("; ")}
                              className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-amber-100 text-amber-800 text-[10px] font-medium"
                            >
                              <AlertTriangle className="w-3 h-3" />
                              Flagged
                            </span>
                          )}
                        </div>
                        <input
                          type="text"
                          disabled={isFinalized}
                          value={val}
                          onChange={(e) =>
                            setEditedScalars((prev) => ({
                              ...prev,
                              [key]: e.target.value,
                            }))
                          }
                          className={`w-full px-2.5 py-1.5 rounded-md text-sm border focus:outline-none focus:ring-2 ${
                            flagged
                              ? "border-amber-400 bg-amber-50/40 focus:ring-amber-500"
                              : "border-slate-300 focus:ring-slate-900"
                          }`}
                        />
                        {flagged && (
                          <p className="text-[11px] text-amber-700 mt-0.5">
                            {reasons[0]}
                          </p>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}

              {lineItems.length > 0 && (
                <div className="pt-2">
                  <p className="text-xs font-medium text-slate-700 mb-1.5">
                    Line Items ({lineItems.length})
                  </p>
                  <div className="border border-slate-200 rounded-lg overflow-x-auto">
                    <table className="w-full text-xs text-left">
                      <thead className="bg-slate-50 text-slate-500">
                        <tr>
                          <th className="px-2.5 py-1.5">Description</th>
                          <th className="px-2.5 py-1.5">Qty</th>
                          <th className="px-2.5 py-1.5">Unit Price</th>
                          <th className="px-2.5 py-1.5">Amount</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {lineItems.map((it, idx) => (
                          <tr key={idx}>
                            <td className="px-2.5 py-1.5">{String(it.description ?? "—")}</td>
                            <td className="px-2.5 py-1.5">{String(it.quantity ?? "—")}</td>
                            <td className="px-2.5 py-1.5">{String(it.unit_price ?? "—")}</td>
                            <td className="px-2.5 py-1.5 font-mono">{String(it.amount ?? "—")}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {doc.rows.length === 0 && statementRows.length > 0 && (
                <div className="pt-2">
                  <p className="text-xs font-medium text-slate-700 mb-1.5">
                    Extracted Rows ({statementRows.length})
                  </p>
                  <div className="border border-slate-200 rounded-lg overflow-x-auto max-h-48">
                    <table className="w-full text-xs text-left">
                      <thead className="bg-slate-50 text-slate-500">
                        <tr>
                          <th className="px-2.5 py-1.5">Date</th>
                          <th className="px-2.5 py-1.5">Description</th>
                          <th className="px-2.5 py-1.5">Debit/Amt</th>
                          <th className="px-2.5 py-1.5">Credit/Dir</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {statementRows.map((row, idx) => (
                          <tr key={idx}>
                            <td className="px-2.5 py-1.5">{String(row.date ?? "—")}</td>
                            <td className="px-2.5 py-1.5">{String(row.description ?? "—")}</td>
                            <td className="px-2.5 py-1.5 font-mono">
                              {String(row.debit ?? row.amount ?? "—")}
                            </td>
                            <td className="px-2.5 py-1.5 font-mono">
                              {String(row.credit ?? row.direction ?? "—")}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </section>

            {/* Validation Checklist */}
            <section className="bg-white border border-slate-200 rounded-xl p-4 space-y-2.5">
              <h2 className="text-sm font-semibold text-slate-900">
                Validation Checklist
              </h2>
              {doc.validation_results.length === 0 ? (
                <p className="text-xs text-slate-500">No validator checks recorded.</p>
              ) : (
                <ul className="space-y-1.5">
                  {doc.validation_results.map((chk, idx) => (
                    <li
                      key={`${chk.check}-${idx}`}
                      className={`flex items-start gap-2 p-2 rounded-lg text-xs border ${
                        chk.passed
                          ? "bg-emerald-50/60 border-emerald-200 text-emerald-900"
                          : "bg-red-50 border-red-200 text-red-900"
                      }`}
                    >
                      {chk.passed ? (
                        <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0 mt-0.5" />
                      ) : (
                        <XCircle className="w-4 h-4 text-red-600 shrink-0 mt-0.5" />
                      )}
                      <div>
                        <span className="font-semibold">{chk.check}:</span>{" "}
                        <span>{chk.detail}</span>
                      </div>
                    </li>
                  ))}
                </ul>
              )}
            </section>

            {doc.doc_type === "cheque" && !doc.cheque_direction && !isFinalized && (
              <div className="p-3 rounded-xl bg-amber-50 border border-amber-300 text-xs text-amber-900 flex items-start gap-2">
                <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
                <div>
                  <span className="font-semibold">Cheque direction undetermined:</span>{" "}
                  Confirm below whether this cheque was <span className="font-semibold">sent</span> (issued) or{" "}
                  <span className="font-semibold">received</span> (deposited) before approving.
                </div>
              </div>
            )}

            {doc.rows.length > 0 ? (
              <section className="bg-white border border-slate-200 rounded-xl p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-900">
                      Statement / List Rows ({doc.rows.length})
                    </h2>
                    <p className="text-xs text-slate-500">
                      Review mapped accounts and approve or void each row individually.
                    </p>
                  </div>
                  <span className="text-xs font-mono text-slate-600">
                    {doc.rows.filter((r) => r.status === "posted").length} posted •{" "}
                    {doc.rows.filter((r) => r.status === "draft").length} draft
                  </span>
                </div>

                <div className="border border-slate-200 rounded-lg overflow-x-auto">
                  <table className="w-full text-xs text-left">
                    <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                      <tr>
                        <th className="px-2.5 py-2">#</th>
                        <th className="px-2.5 py-2">Date</th>
                        <th className="px-2.5 py-2">Description</th>
                        <th className="px-2.5 py-2">Amount</th>
                        <th className="px-2.5 py-2">Debit Account</th>
                        <th className="px-2.5 py-2">Credit Account</th>
                        <th className="px-2.5 py-2">Category</th>
                        <th className="px-2.5 py-2">Status</th>
                        <th className="px-2.5 py-2 text-right">Actions</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {doc.rows.map((row) => {
                        const edit = rowEdits[row.transaction_id] || {
                          debitAccountId: "",
                          creditAccountId: "",
                          category: row.category || "",
                        };
                        const rowLocked = isFinalized || row.status !== "draft";
                        const busy = rowBusyId === row.transaction_id;

                        return (
                          <tr
                            key={row.transaction_id}
                            className={row.is_duplicate ? "bg-amber-50/50" : undefined}
                          >
                            <td className="px-2.5 py-2 font-mono text-slate-500">
                              {row.row_index + 1}
                            </td>
                            <td className="px-2.5 py-2 whitespace-nowrap font-mono">
                              {row.txn_date}
                            </td>
                            <td className="px-2.5 py-2 max-w-[200px]">
                              <div className="font-medium text-slate-800 truncate" title={row.description || ""}>
                                {row.description || row.counterparty || "—"}
                              </div>
                              {row.is_duplicate && (
                                <span
                                  title={row.duplicate_detail || "Potential duplicate"}
                                  className="inline-flex items-center gap-1 mt-0.5 px-1.5 py-0.5 rounded bg-amber-100 text-amber-800 text-[10px] font-medium"
                                >
                                  <AlertTriangle className="w-3 h-3" />
                                  Duplicate
                                </span>
                              )}
                            </td>
                            <td className="px-2.5 py-2 whitespace-nowrap">
                              <div className="font-mono font-medium text-slate-900">
                                {formatINR(row.amount)}
                              </div>
                              <span
                                className={`text-[10px] font-medium ${
                                  row.direction === "received"
                                    ? "text-emerald-700"
                                    : "text-rose-700"
                                }`}
                              >
                                {row.direction}
                              </span>
                            </td>
                            <td className="px-2.5 py-2 min-w-[140px]">
                              <select
                                disabled={rowLocked || busy}
                                value={edit.debitAccountId}
                                onChange={(e) =>
                                  setRowEdits((prev) => ({
                                    ...prev,
                                    [row.transaction_id]: {
                                      ...edit,
                                      debitAccountId: e.target.value,
                                    },
                                  }))
                                }
                                className="w-full px-1.5 py-1 border border-slate-300 rounded bg-white text-[11px]"
                              >
                                <option value="">Debit account...</option>
                                {accounts.map((a) => (
                                  <option key={a.id} value={a.id}>
                                    {a.code} — {a.name}
                                  </option>
                                ))}
                              </select>
                            </td>
                            <td className="px-2.5 py-2 min-w-[140px]">
                              <select
                                disabled={rowLocked || busy}
                                value={edit.creditAccountId}
                                onChange={(e) =>
                                  setRowEdits((prev) => ({
                                    ...prev,
                                    [row.transaction_id]: {
                                      ...edit,
                                      creditAccountId: e.target.value,
                                    },
                                  }))
                                }
                                className="w-full px-1.5 py-1 border border-slate-300 rounded bg-white text-[11px]"
                              >
                                <option value="">Credit account...</option>
                                {accounts.map((a) => (
                                  <option key={a.id} value={a.id}>
                                    {a.code} — {a.name}
                                  </option>
                                ))}
                              </select>
                            </td>
                            <td className="px-2.5 py-2 min-w-[110px]">
                              <input
                                type="text"
                                disabled={rowLocked || busy}
                                value={edit.category}
                                onChange={(e) =>
                                  setRowEdits((prev) => ({
                                    ...prev,
                                    [row.transaction_id]: {
                                      ...edit,
                                      category: e.target.value,
                                    },
                                  }))
                                }
                                className="w-full px-1.5 py-1 border border-slate-300 rounded text-[11px]"
                              />
                            </td>
                            <td className="px-2.5 py-2">
                              <span
                                className={`px-2 py-0.5 rounded-full text-[10px] font-medium ${
                                  row.status === "posted"
                                    ? "bg-emerald-50 text-emerald-700"
                                    : row.status === "void"
                                      ? "bg-slate-100 text-slate-500"
                                      : "bg-amber-50 text-amber-700"
                                }`}
                              >
                                {row.status}
                              </span>
                            </td>
                            <td className="px-2.5 py-2 text-right whitespace-nowrap space-x-1">
                              {row.status === "draft" && !isFinalized ? (
                                <>
                                  <button
                                    type="button"
                                    disabled={busy}
                                    onClick={() => handleApproveRow(row)}
                                    className="px-2 py-1 rounded bg-emerald-600 text-white text-[11px] font-medium hover:bg-emerald-700 disabled:opacity-50 cursor-pointer"
                                  >
                                    {busy ? "..." : "Approve"}
                                  </button>
                                  <button
                                    type="button"
                                    disabled={busy}
                                    onClick={() => handleRejectRow(row)}
                                    className="px-2 py-1 rounded border border-rose-300 text-rose-700 bg-rose-50 hover:bg-rose-100 text-[11px] font-medium disabled:opacity-50 cursor-pointer"
                                  >
                                    Void
                                  </button>
                                </>
                              ) : (
                                <span className="text-[11px] text-slate-400">—</span>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                {!isFinalized && (
                  <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-slate-100">
                    <div className="flex items-center gap-2">
                      <input
                        type="text"
                        value={rejectReason}
                        onChange={(e) => setRejectReason(e.target.value)}
                        placeholder="Optional document rejection reason..."
                        className="px-2.5 py-1.5 border border-slate-300 rounded-lg text-xs w-56"
                      />
                      <button
                        type="button"
                        disabled={submitting}
                        onClick={handleReject}
                        className="px-3 py-1.5 rounded-lg border border-rose-300 text-rose-700 bg-rose-50 hover:bg-rose-100 text-xs font-medium disabled:opacity-50 cursor-pointer"
                      >
                        Reject Entire Document
                      </button>
                    </div>
                  </div>
                )}
              </section>
            ) : (
            <>
            {/* Double-Entry Journal Lines */}
            <section className="bg-white border border-slate-200 rounded-xl p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-sm font-semibold text-slate-900">
                  Proposed Journal Entry
                </h2>
                <span
                  className={`px-2.5 py-0.5 rounded-full text-xs font-medium ${
                    balanceState.balanced
                      ? "bg-emerald-50 text-emerald-700 border border-emerald-200"
                      : "bg-red-50 text-red-700 border border-red-200"
                  }`}
                >
                  {balanceState.balanced
                    ? `Balanced (${formatINR(balanceState.debitPaise / 100)})`
                    : `Unbalanced (Diff: ${formatINR(Math.abs(balanceState.diffPaise) / 100)})`}
                </span>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-4 gap-2.5">
                <div>
                  <label className="block text-[11px] font-medium text-slate-600 mb-1">
                    Direction
                  </label>
                  <select
                    disabled={isFinalized}
                    value={direction}
                    onChange={(e) => setDirection(e.target.value as TxnDirection)}
                    className="w-full px-2 py-1.5 border border-slate-300 rounded-md text-xs bg-white"
                  >
                    <option value="sent">sent (Expense)</option>
                    <option value="received">received (Income)</option>
                  </select>
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-slate-600 mb-1">
                    Category
                  </label>
                  <input
                    type="text"
                    disabled={isFinalized}
                    value={category}
                    onChange={(e) => setCategory(e.target.value)}
                    placeholder="e.g. Office Supplies"
                    className="w-full px-2 py-1.5 border border-slate-300 rounded-md text-xs"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-slate-600 mb-1">
                    Counterparty
                  </label>
                  <input
                    type="text"
                    disabled={isFinalized}
                    value={counterparty}
                    onChange={(e) => setCounterparty(e.target.value)}
                    className="w-full px-2 py-1.5 border border-slate-300 rounded-md text-xs"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-slate-600 mb-1">
                    Txn Date
                  </label>
                  <input
                    type="date"
                    disabled={isFinalized}
                    value={txnDate}
                    onChange={(e) => setTxnDate(e.target.value)}
                    className="w-full px-2 py-1.5 border border-slate-300 rounded-md text-xs"
                  />
                </div>
              </div>

              <div className="border border-slate-200 rounded-lg overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                    <tr>
                      <th className="px-2.5 py-2">Account</th>
                      <th className="px-2.5 py-2 w-28">Debit (₹)</th>
                      <th className="px-2.5 py-2 w-28">Credit (₹)</th>
                      <th className="px-2 py-2 w-10"></th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {lines.map((ln) => (
                      <tr key={ln.key}>
                        <td className="px-2.5 py-2">
                          <select
                            disabled={isFinalized}
                            value={ln.account_id}
                            onChange={(e) =>
                              updateLine(ln.key, { account_id: e.target.value })
                            }
                            className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white text-xs"
                          >
                            <option value="">Select account...</option>
                            {accounts.map((acc) => (
                              <option key={acc.id} value={acc.id}>
                                {acc.code} — {acc.name} ({acc.type})
                              </option>
                            ))}
                          </select>
                        </td>
                        <td className="px-2.5 py-2">
                          <input
                            type="text"
                            disabled={isFinalized}
                            value={ln.debit}
                            onChange={(e) => updateLine(ln.key, { debit: e.target.value })}
                            className="w-full px-2 py-1.5 border border-slate-300 rounded font-mono text-right"
                          />
                        </td>
                        <td className="px-2.5 py-2">
                          <input
                            type="text"
                            disabled={isFinalized}
                            value={ln.credit}
                            onChange={(e) => updateLine(ln.key, { credit: e.target.value })}
                            className="w-full px-2 py-1.5 border border-slate-300 rounded font-mono text-right"
                          />
                        </td>
                        <td className="px-2 py-2 text-center">
                          {!isFinalized && lines.length > 2 && (
                            <button
                              type="button"
                              onClick={() => removeLine(ln.key)}
                              className="text-slate-400 hover:text-red-600 cursor-pointer"
                              title="Remove line"
                            >
                              <Trash2 className="w-4 h-4" />
                            </button>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                  <tfoot className="bg-slate-50 border-t border-slate-200 font-medium">
                    <tr>
                      <td className="px-2.5 py-2">
                        {!isFinalized && (
                          <button
                            type="button"
                            onClick={addLine}
                            className="inline-flex items-center gap-1 text-xs text-slate-700 hover:text-slate-900 cursor-pointer"
                          >
                            <Plus className="w-3.5 h-3.5" />
                            Add line
                          </button>
                        )}
                      </td>
                      <td className="px-2.5 py-2 text-right font-mono">
                        {formatINR(balanceState.debitPaise / 100)}
                      </td>
                      <td className="px-2.5 py-2 text-right font-mono">
                        {formatINR(balanceState.creditPaise / 100)}
                      </td>
                      <td></td>
                    </tr>
                  </tfoot>
                </table>
              </div>

              {!isFinalized && (
                <div className="flex flex-wrap items-center justify-between gap-3 pt-2">
                  <div className="flex items-center gap-2">
                    <input
                      type="text"
                      value={rejectReason}
                      onChange={(e) => setRejectReason(e.target.value)}
                      placeholder="Optional rejection reason..."
                      className="px-2.5 py-1.5 border border-slate-300 rounded-lg text-xs w-48"
                    />
                    <button
                      type="button"
                      disabled={submitting}
                      onClick={handleReject}
                      className="px-3 py-2 rounded-lg border border-rose-300 text-rose-700 bg-rose-50 hover:bg-rose-100 text-xs font-medium disabled:opacity-50 cursor-pointer"
                    >
                      Reject
                    </button>
                  </div>

                  <button
                    type="button"
                    disabled={submitting || !balanceState.balanced}
                    onClick={handleApprove}
                    className="px-4 py-2 rounded-lg bg-emerald-600 text-white text-sm font-medium hover:bg-emerald-700 disabled:opacity-50 cursor-pointer"
                  >
                    {submitting ? "Posting..." : "Approve & Post"}
                  </button>
                </div>
              )}
            </section>
            </>
            )}

            {/* Collapsible Agent Trace Panel */}
            <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
              <button
                type="button"
                onClick={() => setTraceOpen((open) => !open)}
                className="w-full px-4 py-3 flex items-center justify-between text-sm font-semibold text-slate-900 hover:bg-slate-50 cursor-pointer"
              >
                <span>Agent Trace ({doc.trace_events.length} events)</span>
                {traceOpen ? (
                  <ChevronDown className="w-4 h-4 text-slate-500" />
                ) : (
                  <ChevronRight className="w-4 h-4 text-slate-500" />
                )}
              </button>

              {traceOpen && (
                <div className="border-t border-slate-200 divide-y divide-slate-100">
                  {doc.trace_events.map((ev) => (
                    <div key={ev.id} className="px-4 py-2.5 text-xs space-y-1">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <span className="font-mono font-semibold text-slate-900">
                            {ev.node}
                          </span>
                          <span
                            className={`px-1.5 py-0.5 rounded text-[10px] font-medium ${
                              ev.status === "ok"
                                ? "bg-emerald-50 text-emerald-700"
                                : ev.status === "skipped"
                                  ? "bg-slate-100 text-slate-600"
                                  : ev.status === "retry"
                                    ? "bg-amber-50 text-amber-700"
                                    : "bg-red-50 text-red-700"
                            }`}
                          >
                            {ev.status}
                          </span>
                        </div>
                        <span className="text-slate-500 font-mono">
                          {ev.duration_ms ?? 0}ms
                          {ev.tokens_in || ev.tokens_out
                            ? ` • ${ev.tokens_in ?? 0} in / ${ev.tokens_out ?? 0} out`
                            : ""}
                        </span>
                      </div>
                      {ev.error && (
                        <p className="text-red-600 font-mono">{ev.error}</p>
                      )}
                      {ev.output_summary && (
                        <pre className="text-[11px] bg-slate-50 p-2 rounded overflow-x-auto text-slate-700">
                          {JSON.stringify(ev.output_summary, null, 2)}
                        </pre>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>
        </div>
      </div>
    </AppShell>
  );
}
