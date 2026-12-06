import React from "react";
import type { DocumentStatus } from "../types/api";

const STYLES: Record<DocumentStatus, string> = {
  indexed:
    "bg-emerald-100 text-emerald-700 dark:bg-emerald-950/80 dark:text-emerald-300",
  extracted:
    "bg-sky-100 text-sky-700 dark:bg-sky-950/80 dark:text-sky-300",
  processing:
    "bg-amber-100 text-amber-700 dark:bg-amber-950/80 dark:text-amber-300",
  pending:
    "bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300",
  failed:
    "bg-rose-100 text-rose-700 dark:bg-rose-950/80 dark:text-rose-300",
};

export const StatusBadge: React.FC<{ status: DocumentStatus }> = ({ status }) => (
  <span
    className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium capitalize ${STYLES[status]}`}
  >
    {status}
  </span>
);
