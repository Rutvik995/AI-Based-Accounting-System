"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import {
  BarChart3,
  BookOpen,
  CheckSquare,
  FileUp,
} from "lucide-react";

import {
  ApiError,
  AuthUser,
  ensureAutoSession,
  getAuthUser,
  getToken,
} from "@/lib/api";

const NAV_ITEMS = [
  { href: "/dashboard", label: "Dashboard", icon: BarChart3 },
  { href: "/upload", label: "Upload", icon: FileUp },
  { href: "/review", label: "Review Queue", icon: CheckSquare },
  { href: "/ledger", label: "Ledger & Txns", icon: BookOpen },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const [user, setUser] = useState<AuthUser | null>(null);
  const [ready, setReady] = useState(false);
  const [sessionError, setSessionError] = useState<string | null>(null);

  const initWorkspace = useCallback(async () => {
    setSessionError(null);
    try {
      const token = getToken();
      let u = getAuthUser();
      if (!token || !u) {
        await ensureAutoSession();
        u = getAuthUser();
      }
      setUser(u);
      setReady(true);
    } catch (err) {
      if (err instanceof ApiError && (err.status === 404 || err.status === 403)) {
        router.replace("/login");
        return;
      }
      setSessionError(
        err instanceof Error
          ? err.message
          : "Unable to connect to the backend workspace."
      );
    }
  }, [router]);

  useEffect(() => {
    void initWorkspace();
  }, [initWorkspace]);

  if (!ready) {
    return (
      <div className="min-h-screen flex items-center justify-center px-4 text-sm text-slate-500">
        {sessionError ? (
          <div className="bg-white border border-red-200 rounded-xl p-5 max-w-md w-full space-y-3 text-center">
            <p className="text-red-700 font-medium">{sessionError}</p>
            <button
              type="button"
              onClick={() => void initWorkspace()}
              className="px-4 py-2 rounded-lg bg-slate-900 text-white text-xs font-medium hover:bg-slate-800 cursor-pointer"
            >
              Retry Connection
            </button>
          </div>
        ) : (
          "Opening workspace..."
        )}
      </div>
    );
  }

  return (
    <div className="min-h-screen flex flex-col">
      <header className="bg-white border-b border-slate-200 sticky top-0 z-20">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-4">
          <div className="flex items-center gap-6">
            <Link
              href="/dashboard"
              className="font-semibold text-slate-900 tracking-tight text-base"
            >
              AI Accounting
            </Link>
            <nav className="flex items-center gap-1">
              {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
                const active =
                  pathname === href || pathname.startsWith(`${href}/`);
                return (
                  <Link
                    key={href}
                    href={href}
                    className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md text-sm font-medium transition-colors ${
                      active
                        ? "bg-slate-900 text-white"
                        : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
                    }`}
                  >
                    <Icon className="w-4 h-4" />
                    <span>{label}</span>
                  </Link>
                );
              })}
            </nav>
          </div>
          <div className="flex items-center gap-3 text-sm">
            <span className="text-slate-600 hidden sm:inline">
              {user?.name || "Demo Workspace"}
            </span>
          </div>
        </div>
      </header>
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6">
        {children}
      </main>
    </div>
  );
}
