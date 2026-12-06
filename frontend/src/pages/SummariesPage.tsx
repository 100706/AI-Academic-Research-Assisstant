import React, { useState } from "react";
import { BookOpen } from "lucide-react";
import { api } from "../services/api";
import type { DocumentItem, SummarizeResponse } from "../types/api";
import { CitationInspector } from "../components/CitationInspector";

const SUMMARY_FIELDS: Array<{ key: keyof SummarizeResponse["summary"]; label: string }> = [
  { key: "research_problem", label: "1. Research Problem" },
  { key: "research_objectives", label: "2. Research Objectives" },
  { key: "proposed_methodology", label: "3. Proposed Methodology" },
  { key: "dataset_used", label: "4. Dataset Used" },
  { key: "key_findings", label: "5. Key Findings" },
  { key: "results", label: "6. Results" },
  { key: "limitations", label: "7. Limitations" },
  { key: "future_scope", label: "8. Future Scope" },
];

export const SummariesPage: React.FC<{ documents: DocumentItem[] }> = ({
  documents,
}) => {
  const indexedDocs = documents.filter((d) => d.status === "indexed");
  const [selectedId, setSelectedId] = useState<string>("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SummarizeResponse | null>(null);

  const handleSummarize = async () => {
    const target = selectedId || indexedDocs[0]?.id;
    if (!target) return;
    setLoading(true);
    setError(null);
    try {
      const data = await api.summarizePaper(target);
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Summarization failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Structured Paper Summaries</h1>
        <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
          Generate an 8-part academic breakdown with inline page references and inspectable sources.
        </p>
      </div>

      <div className="flex flex-col gap-3 rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900 sm:flex-row">
        <select
          value={selectedId || indexedDocs[0]?.id || ""}
          onChange={(e) => setSelectedId(e.target.value)}
          className="flex-1 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
        >
          {indexedDocs.length === 0 ? (
            <option value="">No indexed papers available</option>
          ) : (
            indexedDocs.map((d) => (
              <option key={d.id} value={d.id}>
                {d.title || d.filename} ({d.filename})
              </option>
            ))
          )}
        </select>
        <button
          onClick={handleSummarize}
          disabled={loading || indexedDocs.length === 0}
          className="inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-5 py-2 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
        >
          <BookOpen className="h-4 w-4" />
          {loading ? "Summarizing..." : "Generate Summary"}
        </button>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-200">
          {error}
        </div>
      )}

      {result && (
        <div className="grid gap-6 lg:grid-cols-12">
          <div className="grid gap-4 sm:grid-cols-2 lg:col-span-8">
            {SUMMARY_FIELDS.map(({ key, label }) => (
              <div
                key={key}
                className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900"
              >
                <h3 className="text-xs font-semibold uppercase tracking-wider text-indigo-600 dark:text-indigo-400">
                  {label}
                </h3>
                <p className="mt-2 text-sm leading-relaxed text-slate-700 dark:text-slate-300">
                  {result.summary[key]}
                </p>
              </div>
            ))}
          </div>

          <div className="lg:col-span-4">
            <CitationInspector
              citations={result.citations}
              selectedCitation={result.citations[0] ?? null}
              onSelect={() => {}}
            />
          </div>
        </div>
      )}
    </div>
  );
};
