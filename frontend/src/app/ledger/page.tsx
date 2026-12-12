"use client";

import { useCallback, useEffect, useState } from "react";

import { AppShell } from "@/components/AppShell";
import {
  AccountLedgerOut,
  api,
  ApiError,
  formatINR,
  TransactionOut,
  TxnDirection,
  TxnStatus,
} from "@/lib/api";

export default function LedgerPage() {
  const [tab, setTab] = useState<"transactions" | "ledger">("transactions");
  const [startDate, setStartDate] = useState("");
  const [endDate, setEndDate] = useState("");
  const [category, setCategory] = useState("");
  const [direction, setDirection] = useState<TxnDirection | "">("");
  const [statusFilter, setStatusFilter] = useState<TxnStatus | "">("");

  const [txns, setTxns] = useState<TransactionOut[]>([]);
  const [ledgerAccounts, setLedgerAccounts] = useState<AccountLedgerOut[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [txnRows, ledgerRes] = await Promise.all([
        api.listTransactions({
          start_date: startDate || undefined,
          end_date: endDate || undefined,
          category: category || undefined,
          direction,
          status: statusFilter,
        }),
        api.getLedger({
          start_date: startDate || undefined,
          end_date: endDate || undefined,
          include_drafts: statusFilter === "draft",
        }),
      ]);
      setTxns(txnRows);
      setLedgerAccounts(ledgerRes.accounts);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load ledger.");
    } finally {
      setLoading(false);
    }
  }, [startDate, endDate, category, direction, statusFilter]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  return (
    <AppShell>
      <div className="space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-xl font-semibold text-slate-900">
              Transactions & General Ledger
            </h1>
            <p className="text-sm text-slate-500 mt-0.5">
              Filter double-entry transactions and inspect account-by-account journal lines.
            </p>
          </div>
          <div className="flex rounded-lg border border-slate-200 bg-white p-1">
            <button
              type="button"
              onClick={() => setTab("transactions")}
              className={`px-3 py-1 rounded-md text-xs font-medium cursor-pointer ${
                tab === "transactions" ? "bg-slate-900 text-white" : "text-slate-600"
              }`}
            >
              Transactions ({txns.length})
            </button>
            <button
              type="button"
              onClick={() => setTab("ledger")}
              className={`px-3 py-1 rounded-md text-xs font-medium cursor-pointer ${
                tab === "ledger" ? "bg-slate-900 text-white" : "text-slate-600"
              }`}
            >
              General Ledger ({ledgerAccounts.length})
            </button>
          </div>
        </div>

        {/* Filters */}
        <div className="bg-white border border-slate-200 rounded-xl p-4 grid grid-cols-1 sm:grid-cols-5 gap-3">
          <div>
            <label className="block text-xs text-slate-600 mb-1">Start Date</label>
            <input
              type="date"
              value={startDate}
              onChange={(e) => setStartDate(e.target.value)}
              className="w-full px-2.5 py-1.5 border border-slate-300 rounded-md text-xs"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-600 mb-1">End Date</label>
            <input
              type="date"
              value={endDate}
              onChange={(e) => setEndDate(e.target.value)}
              className="w-full px-2.5 py-1.5 border border-slate-300 rounded-md text-xs"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-600 mb-1">Category</label>
            <input
              type="text"
              value={category}
              onChange={(e) => setCategory(e.target.value)}
              placeholder="e.g. Office Supplies"
              className="w-full px-2.5 py-1.5 border border-slate-300 rounded-md text-xs"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-600 mb-1">Direction</label>
            <select
              value={direction}
              onChange={(e) => setDirection(e.target.value as TxnDirection | "")}
              className="w-full px-2.5 py-1.5 border border-slate-300 rounded-md text-xs bg-white"
            >
              <option value="">All</option>
              <option value="sent">sent (Expense)</option>
              <option value="received">received (Income)</option>
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-600 mb-1">Status</label>
            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value as TxnStatus | "")}
              className="w-full px-2.5 py-1.5 border border-slate-300 rounded-md text-xs bg-white"
            >
              <option value="">All</option>
              <option value="posted">posted</option>
              <option value="draft">draft</option>
              <option value="void">void</option>
            </select>
          </div>
        </div>

        {error && (
          <div className="p-3 rounded-lg bg-red-50 border border-red-200 text-sm text-red-700">
            {error}
          </div>
        )}

        {loading ? (
          <div className="p-8 text-center text-sm text-slate-500">Loading...</div>
        ) : tab === "transactions" ? (
          <div className="bg-white border border-slate-200 rounded-xl overflow-x-auto">
            {txns.length === 0 ? (
              <div className="p-8 text-center text-sm text-slate-500">
                No transactions match the selected filters.
              </div>
            ) : (
              <table className="w-full text-sm text-left">
                <thead className="bg-slate-50 border-b border-slate-200 text-xs uppercase text-slate-500">
                  <tr>
                    <th className="px-4 py-3">Date</th>
                    <th className="px-4 py-3">Counterparty</th>
                    <th className="px-4 py-3">Category</th>
                    <th className="px-4 py-3">Direction</th>
                    <th className="px-4 py-3 text-right">Amount</th>
                    <th className="px-4 py-3">Source</th>
                    <th className="px-4 py-3">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {txns.map((t) => (
                    <tr key={t.id} className="hover:bg-slate-50">
                      <td className="px-4 py-3 font-mono text-xs text-slate-700">
                        {t.txn_date}
                      </td>
                      <td className="px-4 py-3">
                        <p className="font-medium text-slate-900">
                          {t.counterparty || "—"}
                        </p>
                        {t.description && (
                          <p className="text-xs text-slate-500 truncate max-w-xs">
                            {t.description}
                          </p>
                        )}
                      </td>
                      <td className="px-4 py-3 text-slate-700">{t.category || "—"}</td>
                      <td className="px-4 py-3">
                        <span
                          className={`px-2 py-0.5 rounded-full text-xs font-medium ${
                            t.direction === "received"
                              ? "bg-emerald-50 text-emerald-700"
                              : "bg-slate-100 text-slate-700"
                          }`}
                        >
                          {t.direction}
                        </span>
                      </td>
                      <td className="px-4 py-3 text-right font-mono font-medium">
                        {formatINR(t.amount)}
                      </td>
                      <td className="px-4 py-3 text-xs text-slate-500">{t.source}</td>
                      <td className="px-4 py-3 text-xs text-slate-700">{t.status}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        ) : (
          <div className="space-y-4">
            {ledgerAccounts.length === 0 ? (
              <div className="bg-white border border-slate-200 rounded-xl p-8 text-center text-sm text-slate-500">
                No posted journal entries found.
              </div>
            ) : (
              ledgerAccounts.map((acc) => (
                <div
                  key={acc.account_id}
                  className="bg-white border border-slate-200 rounded-xl overflow-hidden"
                >
                  <div className="px-4 py-3 bg-slate-50 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <span className="font-mono text-xs text-slate-500 mr-2">
                        {acc.code}
                      </span>
                      <span className="font-semibold text-sm text-slate-900">
                        {acc.name}
                      </span>
                      <span className="ml-2 text-xs text-slate-500">({acc.type})</span>
                    </div>
                    <div className="flex items-center gap-4 text-xs font-mono">
                      <span>DR: {formatINR(acc.total_debit)}</span>
                      <span>CR: {formatINR(acc.total_credit)}</span>
                      <span className="font-semibold text-slate-900">
                        Net: {formatINR(acc.net_balance)}
                      </span>
                    </div>
                  </div>
                  <table className="w-full text-xs text-left">
                    <thead className="text-slate-500 border-b border-slate-100">
                      <tr>
                        <th className="px-4 py-2">Date</th>
                        <th className="px-4 py-2">Counterparty / Memo</th>
                        <th className="px-4 py-2 text-right">Debit</th>
                        <th className="px-4 py-2 text-right">Credit</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {acc.lines.map((ln) => (
                        <tr key={ln.line_id}>
                          <td className="px-4 py-2 font-mono">{ln.entry_date}</td>
                          <td className="px-4 py-2">
                            {ln.counterparty ? `${ln.counterparty} — ` : ""}
                            {ln.memo || "—"}
                          </td>
                          <td className="px-4 py-2 text-right font-mono">
                            {Number(ln.debit) > 0 ? formatINR(ln.debit) : "—"}
                          </td>
                          <td className="px-4 py-2 text-right font-mono">
                            {Number(ln.credit) > 0 ? formatINR(ln.credit) : "—"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ))
            )}
          </div>
        )}
      </div>
    </AppShell>
  );
}
