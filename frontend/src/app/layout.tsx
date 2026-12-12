import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AI Accounting Assistant",
  description: "Agentic document extraction and double-entry ledger workspace",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased bg-slate-50 text-slate-900">{children}</body>
    </html>
  );
}
