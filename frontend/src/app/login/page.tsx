"use client";

import { useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";

import { ApiError, ensureAutoSession } from "@/lib/api";

export default function LoginPage() {
  const router = useRouter();
  const [error, setError] = useState<string | null>(null);

  const enterWorkspace = useCallback(async () => {
    setError(null);
    try {
      await ensureAutoSession();
      router.replace("/dashboard");
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err.message
          : "Unable to connect to backend workspace."
      );
    }
  }, [router]);

  useEffect(() => {
    void enterWorkspace();
  }, [enterWorkspace]);

  return (
    <div className="min-h-screen flex items-center justify-center px-4 bg-slate-50">
      <div className="w-full max-w-md bg-white border border-slate-200 rounded-xl shadow-sm p-6 text-center space-y-3">
        <h1 className="text-lg font-semibold text-slate-900">
          AI Accounting Assistant
        </h1>
        {error ? (
          <>
            <p className="text-sm text-red-700">{error}</p>
            <button
              type="button"
              onClick={() => void enterWorkspace()}
              className="px-4 py-2 rounded-lg bg-slate-900 text-white text-sm font-medium hover:bg-slate-800 cursor-pointer"
            >
              Retry
            </button>
          </>
        ) : (
          <p className="text-sm text-slate-500">
            Entering workspace without login...
          </p>
        )}
      </div>
    </div>
  );
}
