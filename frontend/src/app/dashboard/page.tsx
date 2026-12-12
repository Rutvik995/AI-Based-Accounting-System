"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { AppShell } from "@/components/AppShell";
import { api, ApiError, formatINR, ReportsSummaryResponse } from "@/lib/api";

export default function DashboardPage() {
  const [summary, setSummary] = useState<ReportsSummaryResponse | null>(null);
  const [needsReviewCount, setNeedsReviewCount] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const [rep, reviewDocs] = await Promise.all([
          api.getReportsSummary(),
          api.listDocuments("needs_review"),
        ]);
        if (!active) return;
        setSummary(rep);
        setNeedsReviewCount(reviewDocs.length);
      } catch (err) {
        if (active) {
          setError(err instanceof ApiError ? err.message : "Failed to load dashboard.");
        }
      } finally {
        if (active) setLoading(false);
      }
    }
    void load();
    return () => {
      active = false;
    };
  }, []);

  const totalIncome =
    summary?.by_month.reduce((acc, row) => acc + Number(row.income), 0) ?? 0;
  const totalExpense =
    summary?.by_month.reduce((acc, row) => acc + Number(row.expense), 0) ?? 0;
  const netProfit = totalIncome - totalExpense;

  const monthlyData =
    summary?.by_month.map((m) => ({
      month: m.month,
      Income: Number(m.income),
      Expense: Number(m.expense),
    })) ?? [];

  const categoryData =
    summary?.by_category.map((c) => ({
      label: `${c.category} (${c.direction})`,
      Total: Number(c.total),
    })) ?? [];

  return (
    <AppShell>
      <div className="space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-xl font-semibold text-slate-900">
              Financial Dashboard
            </h1>
            <p className="text-sm text-slate-500 mt-0.5">
              Posted double-entry metrics, category breakdown, and trial balance.
            </p>
          </div>
          <div className="flex gap-2">
            <Link
              href="/upload"
              className="px-3 py-1.5 rounded-lg bg-slate-900 text-white text-xs font-medium hover:bg-slate-800"
            >
              + Upload Bill
            </Link>
            <Link
              href="/review"
              className="px-3 py-1.5 rounded-lg border border-slate-200 bg-white text-slate-700 text-xs font-medium hover:bg-slate-50"
            >
              Review Queue ({needsReviewCount})
            </Link>
          </div>
        </div>

        {error && (
          <div className="p-3 rounded-lg bg-red-50 border border-red-200 text-sm text-red-700">
            {error}
          </div>
        )}

        {loading ? (
          <div className="p-10 text-center text-sm text-slate-500">
            Loading dashboard...
          </div>
        ) : (
          <>
            {/* KPI Cards */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="bg-white border border-slate-200 rounded-xl p-4">
                <p className="text-xs font-medium text-slate-500">Total Income</p>
                <p className="text-2xl font-semibold text-emerald-700 mt-1 font-mono">
                  {formatINR(totalIncome)}
                </p>
              </div>
              <div className="bg-white border border-slate-200 rounded-xl p-4">
                <p className="text-xs font-medium text-slate-500">Total Expenses</p>
                <p className="text-2xl font-semibold text-slate-900 mt-1 font-mono">
                  {formatINR(totalExpense)}
                </p>
              </div>
              <div className="bg-white border border-slate-200 rounded-xl p-4">
                <p className="text-xs font-medium text-slate-500">Net Position</p>
                <p
                  className={`text-2xl font-semibold mt-1 font-mono ${
                    netProfit >= 0 ? "text-emerald-700" : "text-rose-700"
                  }`}
                >
                  {formatINR(netProfit)}
                </p>
              </div>
              <div className="bg-white border border-slate-200 rounded-xl p-4">
                <p className="text-xs font-medium text-slate-500">Needs Review</p>
                <p className="text-2xl font-semibold text-orange-600 mt-1 font-mono">
                  {needsReviewCount}
                </p>
              </div>
            </div>

            {/* Charts */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
              <div className="bg-white border border-slate-200 rounded-xl p-4">
                <h2 className="text-sm font-semibold text-slate-900 mb-4">
                  Monthly Income vs Expense
                </h2>
                {monthlyData.length === 0 ? (
                  <div className="h-64 flex items-center justify-center text-xs text-slate-500">
                    No posted transactions yet.
                  </div>
                ) : (
                  <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={monthlyData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis dataKey="month" tick={{ fontSize: 12 }} />
                        <YAxis tick={{ fontSize: 12 }} />
                        <Tooltip />
                        <Legend />
                        <Bar dataKey="Income" fill="#059669" radius={[4, 4, 0, 0]} />
                        <Bar dataKey="Expense" fill="#0f172a" radius={[4, 4, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                )}
              </div>

              <div className="bg-white border border-slate-200 rounded-xl p-4">
                <h2 className="text-sm font-semibold text-slate-900 mb-4">
                  Category Breakdown
                </h2>
                {categoryData.length === 0 ? (
                  <div className="h-64 flex items-center justify-center text-xs text-slate-500">
                    No category totals yet.
                  </div>
                ) : (
                  <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={categoryData} layout="vertical" margin={{ left: 20 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis type="number" tick={{ fontSize: 12 }} />
                        <YAxis
                          type="category"
                          dataKey="label"
                          width={140}
                          tick={{ fontSize: 11 }}
                        />
                        <Tooltip />
                        <Bar dataKey="Total" fill="#2563eb" radius={[0, 4, 4, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                )}
              </div>
            </div>

            {/* Trial Balance */}
            <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
                <h2 className="text-sm font-semibold text-slate-900">Trial Balance</h2>
                <span className="text-xs text-slate-500">Posted entries only</span>
              </div>
              {!summary || summary.trial_balance.length === 0 ? (
                <div className="p-6 text-center text-xs text-slate-500">
                  No posted journal lines yet.
                </div>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-sm text-left">
                    <thead className="bg-slate-50 border-b border-slate-200 text-xs uppercase text-slate-500">
                      <tr>
                        <th className="px-4 py-2.5">Code</th>
                        <th className="px-4 py-2.5">Account</th>
                        <th className="px-4 py-2.5">Type</th>
                        <th className="px-4 py-2.5 text-right">Debit</th>
                        <th className="px-4 py-2.5 text-right">Credit</th>
                        <th className="px-4 py-2.5 text-right">Balance</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {summary.trial_balance.map((row) => (
                        <tr key={row.account_id}>
                          <td className="px-4 py-2 font-mono text-xs text-slate-500">
                            {row.code}
                          </td>
                          <td className="px-4 py-2 font-medium text-slate-900">
                            {row.name}
                          </td>
                          <td className="px-4 py-2 text-xs text-slate-600">{row.type}</td>
                          <td className="px-4 py-2 text-right font-mono">
                            {formatINR(row.total_debit)}
                          </td>
                          <td className="px-4 py-2 text-right font-mono">
                            {formatINR(row.total_credit)}
                          </td>
                          <td className="px-4 py-2 text-right font-mono font-medium">
                            {formatINR(row.balance)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                    <tfoot className="bg-slate-50 border-t border-slate-200 font-semibold">
                      <tr>
                        <td colSpan={3} className="px-4 py-2.5 text-xs uppercase text-slate-600">
                          Grand Total
                        </td>
                        <td className="px-4 py-2.5 text-right font-mono">
                          {formatINR(summary.grand_total_debit)}
                        </td>
                        <td className="px-4 py-2.5 text-right font-mono">
                          {formatINR(summary.grand_total_credit)}
                        </td>
                        <td></td>
                      </tr>
                    </tfoot>
                  </table>
                </div>
              )}
            </div>
          </>
        )}
      </div>
    </AppShell>
  );
}
