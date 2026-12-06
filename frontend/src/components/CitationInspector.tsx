import React from "react";
import { BookOpenCheck, FileText, X } from "lucide-react";
import type { Citation } from "../types/api";

interface CitationInspectorProps {
  citations: Citation[];
  selectedCitation: Citation | null;
  onSelect: (citation: Citation) => void;
  onClose?: () => void;
}

export const CitationInspector: React.FC<CitationInspectorProps> = ({
  citations,
  selectedCitation,
  onSelect,
  onClose,
}) => {
  if (citations.length === 0) {
    return (
      <div className="flex h-full flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 p-6 text-center text-sm text-slate-500 dark:border-slate-700 dark:text-slate-400">
        <BookOpenCheck className="mb-2 h-6 w-6 opacity-60" />
        <p className="font-medium">No citations selected</p>
        <p className="mt-1 text-xs">
          Ask a question or click a citation chip to inspect the exact retrieved passage.
        </p>
      </div>
    );
  }

  return (
    <div className="flex h-full flex-col rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
      <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3 dark:border-slate-800">
        <div>
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Retrieved Source Passages
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            {citations.length} grounded excerpt{citations.length === 1 ? "" : "s"}
          </p>
        </div>
        {onClose && (
          <button
            onClick={onClose}
            className="rounded-md p-1 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800"
            aria-label="Close citations"
          >
            <X className="h-4 w-4" />
          </button>
        )}
      </div>

      <div className="flex-1 space-y-3 overflow-y-auto p-4">
        {citations.map((cit) => {
          const isSelected = selectedCitation?.chunk_id === cit.chunk_id;
          return (
            <button
              key={cit.chunk_id}
              onClick={() => onSelect(cit)}
              className={`w-full rounded-lg border p-3 text-left transition-all ${
                isSelected
                  ? "border-indigo-500 bg-indigo-50/70 dark:border-indigo-400 dark:bg-indigo-950/40"
                  : "border-slate-200 bg-slate-50/50 hover:border-slate-300 dark:border-slate-800 dark:bg-slate-800/40 dark:hover:border-slate-700"
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-indigo-700 dark:text-indigo-300">
                  <FileText className="h-3.5 w-3.5 shrink-0" />
                  <span className="truncate">{cit.document_name}</span>
                </div>
                <span className="shrink-0 rounded bg-slate-200/80 px-1.5 py-0.5 font-mono text-[11px] text-slate-700 dark:bg-slate-700 dark:text-slate-200">
                  p.{cit.page_number}
                </span>
              </div>
              {cit.title && (
                <p className="mt-1 truncate text-[11px] font-medium text-slate-600 dark:text-slate-400">
                  {cit.title}
                </p>
              )}
              <p className="mt-2 whitespace-pre-wrap text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                {cit.passage}
              </p>
              <div className="mt-2 flex items-center justify-between text-[11px] text-slate-400">
                <span>Source #{cit.source_index}</span>
                <span className="font-mono">score: {cit.score.toFixed(3)}</span>
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
};
