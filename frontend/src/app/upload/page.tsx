"use client";

import Link from "next/link";
import { DragEvent, useEffect, useRef, useState } from "react";
import { CheckCircle2, FileText, Loader2, UploadCloud, XCircle } from "lucide-react";

import { AppShell } from "@/components/AppShell";
import { api, ApiError, DocStatus, DocType, TxnDirection } from "@/lib/api";

interface UploadItem {
  localId: string;
  filename: string;
  documentId?: string;
  status: "uploading" | DocStatus | "error";
  docType?: DocType;
  pageCount?: number;
  duplicate?: boolean;
  error?: string;
}

const TERMINAL_STATUSES = new Set<string>(["needs_review", "approved", "rejected", "failed", "error"]);

const STATUS_BADGE: Record<string, string> = {
  uploading: "bg-slate-100 text-slate-700",
  uploaded: "bg-blue-50 text-blue-700",
  processing: "bg-amber-50 text-amber-700",
  needs_review: "bg-orange-50 text-orange-700 border border-orange-200",
  approved: "bg-emerald-50 text-emerald-700 border border-emerald-200",
  rejected: "bg-rose-50 text-rose-700",
  failed: "bg-red-50 text-red-700",
  error: "bg-red-50 text-red-700",
};

export default function UploadPage() {
  const [items, setItems] = useState<UploadItem[]>([]);
  const [dragging, setDragging] = useState(false);
  const [chequeDirection, setChequeDirection] = useState<TxnDirection | "">("");
  const inputRef = useRef<HTMLInputElement | null>(null);
  const pollingRef = useRef<Record<string, ReturnType<typeof setInterval>>>({});

  useEffect(() => {
    const timers = pollingRef.current;
    return () => {
      Object.values(timers).forEach(clearInterval);
    };
  }, []);

  function updateItem(localId: string, patch: Partial<UploadItem>) {
    setItems((prev) =>
      prev.map((item) => (item.localId === localId ? { ...item, ...patch } : item))
    );
  }

  function startPolling(localId: string, documentId: string) {
    if (pollingRef.current[localId]) {
      clearInterval(pollingRef.current[localId]);
    }
    const timer = setInterval(async () => {
      try {
        const detail = await api.getDocument(documentId);
        updateItem(localId, {
          status: detail.status,
          docType: detail.doc_type,
          pageCount: detail.page_count,
        });
        if (TERMINAL_STATUSES.has(detail.status)) {
          clearInterval(timer);
          delete pollingRef.current[localId];
        }
      } catch (err) {
        updateItem(localId, {
          status: "error",
          error: err instanceof ApiError ? err.message : "Failed to poll status.",
        });
        clearInterval(timer);
        delete pollingRef.current[localId];
      }
    }, 1500);
    pollingRef.current[localId] = timer;
  }

  async function handleFiles(fileList: FileList | null) {
    if (!fileList || fileList.length === 0) return;
    const files = Array.from(fileList);

    for (const file of files) {
      const localId = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
      setItems((prev) => [
        { localId, filename: file.name, status: "uploading" },
        ...prev,
      ]);

      try {
        const uploaded = await api.uploadDocument(file, true, chequeDirection);
        updateItem(localId, {
          documentId: uploaded.id,
          status: uploaded.status,
          docType: uploaded.doc_type,
          pageCount: uploaded.page_count,
          duplicate: uploaded.duplicate,
        });

        if (uploaded.status === "uploaded" || uploaded.status === "failed") {
          const proc = await api.processDocument(uploaded.id, chequeDirection);
          updateItem(localId, { status: proc.status });
          startPolling(localId, uploaded.id);
        } else if (uploaded.status === "processing") {
          startPolling(localId, uploaded.id);
        }
      } catch (err) {
        updateItem(localId, {
          status: "error",
          error: err instanceof ApiError ? err.message : "Upload failed.",
        });
      }
    }
  }

  function onDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragging(false);
    void handleFiles(e.dataTransfer.files);
  }

  return (
    <AppShell>
      <div className="space-y-6">
        <div>
          <h1 className="text-xl font-semibold text-slate-900">Upload Documents</h1>
          <p className="text-sm text-slate-500 mt-1">
            Upload bills, invoices, receipts, cheques, bank statements, or spreadsheets (PNG, JPG, PDF, CSV, XLSX, max 15 MB).
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <p className="text-sm font-medium text-slate-800">
              Cheque Type (if uploading a cheque)
            </p>
            <p className="text-xs text-slate-500">
              Issued cheques are recorded as sent; deposited cheques as received. If left on Ask on review, cheques will pause for confirmation.
            </p>
          </div>
          <select
            value={chequeDirection}
            onChange={(e) => setChequeDirection(e.target.value as TxnDirection | "")}
            className="px-3 py-1.5 border border-slate-300 rounded-lg text-sm bg-white"
          >
            <option value="">Ask on review (unspecified)</option>
            <option value="sent">Issued Cheque (sent)</option>
            <option value="received">Deposited Cheque (received)</option>
          </select>
        </div>

        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          onClick={() => inputRef.current?.click()}
          className={`border-2 border-dashed rounded-xl p-10 text-center cursor-pointer transition-colors bg-white ${
            dragging
              ? "border-slate-900 bg-slate-50"
              : "border-slate-300 hover:border-slate-400"
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            multiple
            accept=".png,.jpg,.jpeg,.pdf,.csv,.xlsx"
            className="hidden"
            onChange={(e) => {
              void handleFiles(e.target.files);
              e.target.value = "";
            }}
          />
          <UploadCloud className="w-10 h-10 text-slate-400 mx-auto mb-3" />
          <p className="text-sm font-medium text-slate-800">
            Drag and drop files here, or click to browse
          </p>
          <p className="text-xs text-slate-500 mt-1">
            Supports multiple PNG, JPG, PDF, CSV, and XLSX files
          </p>
        </div>

        {items.length > 0 && (
          <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
            <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-800">
                Upload & Processing Queue ({items.length})
              </h2>
              <Link
                href="/review"
                className="text-xs font-medium text-slate-700 hover:text-slate-900 underline"
              >
                Go to Review Queue →
              </Link>
            </div>
            <ul className="divide-y divide-slate-100">
              {items.map((item) => (
                <li
                  key={item.localId}
                  className="px-4 py-3 flex flex-wrap items-center justify-between gap-3"
                >
                  <div className="flex items-center gap-3 min-w-0">
                    <FileText className="w-5 h-5 text-slate-400 shrink-0" />
                    <div className="min-w-0">
                      <p className="text-sm font-medium text-slate-900 truncate">
                        {item.filename}
                        {item.duplicate && (
                          <span className="ml-2 text-xs font-normal text-slate-500">
                            (duplicate — existing record)
                          </span>
                        )}
                      </p>
                      <p className="text-xs text-slate-500">
                        {item.docType ? `Type: ${item.docType}` : "Detecting..."}
                        {item.pageCount ? ` • ${item.pageCount} page(s)` : ""}
                        {item.error ? ` • ${item.error}` : ""}
                      </p>
                    </div>
                  </div>

                  <div className="flex items-center gap-3">
                    <span
                      className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium ${
                        STATUS_BADGE[item.status] || "bg-slate-100 text-slate-700"
                      }`}
                    >
                      {(item.status === "uploading" || item.status === "processing") && (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      )}
                      {item.status === "approved" && (
                        <CheckCircle2 className="w-3.5 h-3.5" />
                      )}
                      {(item.status === "error" || item.status === "failed") && (
                        <XCircle className="w-3.5 h-3.5" />
                      )}
                      {item.status}
                    </span>

                    {item.documentId && item.status !== "uploading" && (
                      <Link
                        href={`/review/${item.documentId}`}
                        className="px-2.5 py-1 rounded-md border border-slate-200 text-xs font-medium text-slate-700 hover:bg-slate-50"
                      >
                        Inspect
                      </Link>
                    )}
                  </div>
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </AppShell>
  );
}
