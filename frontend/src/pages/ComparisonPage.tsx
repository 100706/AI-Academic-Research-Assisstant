import React, { useState } from "react";
import { GitCompare, Sparkles } from "lucide-react";
import { api } from "../services/api";
import type { CompareResponse, DocumentItem } from "../types/api";

export const ComparisonPage: React.FC<{ documents: DocumentItem[] }> = ({
  documents,
}) => {
  const indexedDocs = documents.filter((d) => d.status === "indexed");
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [focusTopic, setFocusTopic] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<CompareResponse | null>(null);

  const toggle = (id: string) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  };

  const handleCompare = async () => {
    if (selectedIds.length < 2) return;
    setLoading(true);
    setError(null);
    try {
      const data = await api.comparePapers(selectedIds, focusTopic.trim() || undefined);
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Comparison failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Paper Comparison</h1>
        <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
          Compare multiple papers in a structured matrix separating grounded paper facts from AI-generated interpretations.
        </p>
      </div>

      <div className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
        <div>
          <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
            Select 2–6 Indexed Papers ({selectedIds.length} selected)
          </p>
          {indexedDocs.length < 2 ? (
            <p className="text-xs text-slate-500">
              Upload and index at least 2 papers to run a comparison.
            </p>
          ) : (
            <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
              {indexedDocs.map((doc) => {
                const checked = selectedIds.includes(doc.id);
                return (
                  <label
                    key={doc.id}
                    className={`flex cursor-pointer items-start gap-2.5 rounded-lg border p-3 text-xs transition ${
                      checked
                        ? "border-indigo-500 bg-indigo-50/70 dark:border-indigo-400 dark:bg-indigo-950/40"
                        : "border-slate-200 hover:bg-slate-50 dark:border-slate-800 dark:hover:bg-slate-800/50"
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggle(doc.id)}
                      className="mt-0.5"
                    />
                    <div className="min-w-0">
                      <p className="truncate font-semibold">{doc.title || doc.filename}</p>
                      <p className="truncate text-[11px] text-slate-500">{doc.filename}</p>
                    </div>
                  </label>
                );
              })}
            </div>
          )}
        </div>

        <div className="flex flex-col gap-3 sm:flex-row">
          <input
            type="text"
            value={focusTopic}
            onChange={(e) => setFocusTopic(e.target.value)}
            placeholder="Optional comparison focus (e.g., retrieval latency vs recall)"
            className="flex-1 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
          />
          <button
            onClick={handleCompare}
            disabled={loading || selectedIds.length < 2}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-5 py-2 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
          >
            <GitCompare className="h-4 w-4" />
            {loading ? "Comparing Papers..." : "Generate Comparison"}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-200">
          {error}
        </div>
      )}

      {result && (
        <div className="space-y-6">
          <div className="rounded-xl border border-indigo-200 bg-indigo-50/60 p-5 dark:border-indigo-900/60 dark:bg-indigo-950/30">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-indigo-700 dark:text-indigo-300">
              <Sparkles className="h-4 w-4" />
              AI-Generated Cross-Paper Synthesis (Interpretation)
            </div>
            <p className="mt-2 text-sm leading-relaxed text-slate-800 dark:text-slate-200">
              {result.overall_ai_interpretation}
            </p>
          </div>

          <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 dark:border-slate-800 dark:bg-slate-800/60">
                  <th className="p-3.5 font-semibold">Dimension</th>
                  {result.papers.map((p) => (
                    <th key={p.document_id} className="p-3.5 font-semibold">
                      <div className="max-w-xs truncate">{p.title || p.filename}</div>
                      <span className="font-normal text-slate-500">
                        Stated in Paper
                      </span>
                    </th>
                  ))}
                  <th className="p-3.5 font-semibold text-indigo-700 dark:text-indigo-300">
                    AI Interpretation
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                {result.table.map((row) => (
                  <tr key={row.dimension} className="align-top">
                    <td className="whitespace-nowrap p-3.5 font-semibold text-slate-900 dark:text-slate-100">
                      {row.dimension}
                    </td>
                    {row.cells.map((cell) => (
                      <td
                        key={cell.document_id}
                        className="min-w-[210px] p-3.5 leading-relaxed text-slate-700 dark:text-slate-300"
                      >
                        <p>{cell.stated_in_paper}</p>
                        {cell.page_references.length > 0 && (
                          <p className="mt-1 font-mono text-[10px] text-slate-400">
                            Pages: {cell.page_references.join(", ")}
                          </p>
                        )}
                      </td>
                    ))}
                    <td className="min-w-[220px] bg-indigo-50/30 p-3.5 leading-relaxed text-slate-700 dark:bg-indigo-950/20 dark:text-slate-300">
                      {row.ai_interpretation}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
