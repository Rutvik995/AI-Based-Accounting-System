"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";

import { AppShell } from "@/components/AppShell";
import { api, ApiError, DocStatus, DocumentSummary } from "@/lib/api";

const FILTER_OPTIONS: { label: string; value: DocStatus | "all" }[] = [
  { label: "Needs Review", value: "needs_review" },
  { label: "All", value: "all" },
  { label: "Processing", value: "processing" },
  { label: "Approved", value: "approved" },
  { label: "Rejected", value: "rejected" },
];

const STATUS_CLASS: Record<DocStatus, string> = {
  uploaded: "bg-blue-50 text-blue-700",
  processing: "bg-amber-50 text-amber-700",
  needs_review: "bg-orange-50 text-orange-700 border border-orange-200",
  approved: "bg-emerald-50 text-emerald-700 border border-emerald-200",
  rejected: "bg-rose-50 text-rose-700",
  failed: "bg-red-50 text-red-700",
};

export default function ReviewQueuePage() {
  const [filter, setFilter] = useState<DocStatus | "all">("needs_review");
  const [docs, setDocs] = useState<DocumentSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  async function load(selected: DocStatus | "all") {
    setLoading(true);
    setError(null);
    try {
      const data = await api.listDocuments(selected === "all" ? undefined : selected);
      setDocs(data);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load documents.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void load(filter);
  }, [filter]);

  return (
    <AppShell>
      <div className="space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-xl font-semibold text-slate-900">Review Queue</h1>
            <p className="text-sm text-slate-500 mt-0.5">
              Low-confidence or flagged documents awaiting human verification.
            </p>
          </div>
          <button
            type="button"
            onClick={() => void load(filter)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-200 bg-white text-sm text-slate-700 hover:bg-slate-50 cursor-pointer"
          >
            <RefreshCw className="w-4 h-4" />
            Refresh
          </button>
        </div>

        <div className="flex flex-wrap gap-2">
          {FILTER_OPTIONS.map((opt) => (
            <button
              key={opt.value}
              type="button"
              onClick={() => setFilter(opt.value)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer ${
                filter === opt.value
                  ? "bg-slate-900 text-white"
                  : "bg-white border border-slate-200 text-slate-700 hover:bg-slate-50"
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>

        {error && (
          <div className="p-3 rounded-lg bg-red-50 border border-red-200 text-sm text-red-700">
            {error}
          </div>
        )}

        <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
          {loading ? (
            <div className="p-8 text-center text-sm text-slate-500">
              Loading documents...
            </div>
          ) : docs.length === 0 ? (
            <div className="p-8 text-center text-sm text-slate-500">
              No documents found for this filter.{" "}
              <Link href="/upload" className="text-slate-900 underline">
                Upload a document
              </Link>
              .
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left">
                <thead className="bg-slate-50 border-b border-slate-200 text-xs uppercase text-slate-500">
                  <tr>
                    <th className="px-4 py-3">File</th>
                    <th className="px-4 py-3">Doc Type</th>
                    <th className="px-4 py-3">Confidence</th>
                    <th className="px-4 py-3">Status</th>
                    <th className="px-4 py-3">Uploaded</th>
                    <th className="px-4 py-3 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {docs.map((doc) => {
                    const rawConf = doc.overall_confidence ?? doc.doc_type_confidence;
                    const confPct =
                      rawConf !== null ? `${Math.round(Number(rawConf) * 100)}%` : "—";
                    return (
                      <tr key={doc.id} className="hover:bg-slate-50">
                        <td className="px-4 py-3 font-medium text-slate-900">
                          {doc.original_filename || doc.id.slice(0, 8)}
                          <span className="ml-2 text-xs text-slate-400">
                            ({doc.page_count}p)
                          </span>
                        </td>
                        <td className="px-4 py-3 text-slate-700">{doc.doc_type}</td>
                        <td className="px-4 py-3 font-mono text-slate-700">{confPct}</td>
                        <td className="px-4 py-3">
                          <span
                            className={`px-2 py-0.5 rounded-full text-xs font-medium ${
                              STATUS_CLASS[doc.status]
                            }`}
                          >
                            {doc.status}
                          </span>
                        </td>
                        <td className="px-4 py-3 text-slate-500 text-xs">
                          {new Date(doc.created_at).toLocaleString()}
                        </td>
                        <td className="px-4 py-3 text-right">
                          <Link
                            href={`/review/${doc.id}`}
                            className="inline-flex px-3 py-1.5 rounded-md bg-slate-900 text-white text-xs font-medium hover:bg-slate-800"
                          >
                            Review
                          </Link>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </AppShell>
  );
}
