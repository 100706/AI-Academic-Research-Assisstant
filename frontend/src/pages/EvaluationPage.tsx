import React, { useEffect, useState } from "react";
import { BarChart3, Play } from "lucide-react";
import { api } from "../services/api";
import type { EvaluationRun } from "../types/api";

const MetricBar: React.FC<{ label: string; value: number }> = ({ label, value }) => {
  const pct = Math.round(value * 100);
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
      <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
        <span>{label}</span>
        <span className="font-mono text-sm font-bold text-slate-900 dark:text-slate-100">
          {pct}%
        </span>
      </div>
      <div className="mt-2 h-2 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
        <div
          className="h-full rounded-full bg-indigo-600 transition-all"
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
};

export const EvaluationPage: React.FC = () => {
  const [runs, setRuns] = useState<EvaluationRun[]>([]);
  const [activeRun, setActiveRun] = useState<EvaluationRun | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [topK, setTopK] = useState(4);
  const [useHybrid, setUseHybrid] = useState(true);
  const [useMmr, setUseMmr] = useState(false);
  const [useReranker, setUseReranker] = useState(false);

  useEffect(() => {
    api
      .getEvaluationResults()
      .then((data) => {
        setRuns(data);
        if (data.length > 0) setActiveRun(data[0]);
      })
      .catch(() => {});
  }, []);

  const handleRun = async () => {
    setRunning(true);
    setError(null);
    try {
      const run = await api.runEvaluation({
        top_k: topK,
        use_hybrid: useHybrid,
        use_mmr: useMmr,
        use_reranker: useReranker,
      });
      setRuns((prev) => [run, ...prev]);
      setActiveRun(run);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Evaluation failed");
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">RAG Evaluation</h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Measure real context precision, recall, answer relevance, faithfulness, and latencies on the academic benchmark.
          </p>
        </div>
        <button
          onClick={handleRun}
          disabled={running}
          className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
        >
          <Play className="h-4 w-4" />
          {running ? "Running Benchmark..." : "Run Evaluation"}
        </button>
      </div>

      <div className="flex flex-wrap items-center gap-4 rounded-xl border border-slate-200 bg-white p-4 text-xs dark:border-slate-800 dark:bg-slate-900">
        <label className="flex items-center gap-2 font-medium">
          Top-K:
          <input
            type="number"
            min={1}
            max={15}
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value) || 4)}
            className="w-16 rounded border border-slate-300 bg-slate-50 px-2 py-1 dark:border-slate-700 dark:bg-slate-800"
          />
        </label>
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={useHybrid} onChange={(e) => setUseHybrid(e.target.checked)} />
          Hybrid Search (BM25 + Vector)
        </label>
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={useMmr} onChange={(e) => setUseMmr(e.target.checked)} />
          MMR
        </label>
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={useReranker} onChange={(e) => setUseReranker(e.target.checked)} />
          Cross-Encoder Reranker
        </label>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-200">
          {error}
        </div>
      )}

      {!activeRun ? (
        <div className="rounded-xl border border-dashed border-slate-300 bg-white p-10 text-center text-sm text-slate-500 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-400">
          <BarChart3 className="mx-auto mb-2 h-6 w-6 opacity-60" />
          No evaluation runs recorded yet. Click <strong>Run Evaluation</strong> to benchmark the pipeline.
        </div>
      ) : (
        <div className="space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500 dark:text-slate-400">
            <span>
              Dataset: <strong className="text-slate-800 dark:text-slate-200">{activeRun.dataset_name}</strong> · Mode:{" "}
              <code className="font-mono">{activeRun.metrics.llm_mode}</code>
            </span>
            {runs.length > 1 && (
              <select
                value={activeRun.id}
                onChange={(e) => {
                  const found = runs.find((r) => r.id === e.target.value);
                  if (found) setActiveRun(found);
                }}
                className="rounded border border-slate-200 bg-white px-2.5 py-1 dark:border-slate-700 dark:bg-slate-900"
              >
                {runs.map((r) => (
                  <option key={r.id} value={r.id}>
                    {new Date(r.created_at).toLocaleString()} ({r.metrics.llm_mode})
                  </option>
                ))}
              </select>
            )}
          </div>

          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <MetricBar label="Context Precision" value={activeRun.metrics.context_precision} />
            <MetricBar label="Context Recall" value={activeRun.metrics.context_recall} />
            <MetricBar label="Answer Relevance" value={activeRun.metrics.answer_relevance} />
            <MetricBar label="Faithfulness" value={activeRun.metrics.faithfulness} />
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
              <p className="text-xs text-slate-500">Avg Retrieval Latency</p>
              <p className="mt-1 font-mono text-xl font-bold">
                {activeRun.metrics.avg_retrieval_latency_ms} ms
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
              <p className="text-xs text-slate-500">Avg Generation Latency</p>
              <p className="mt-1 font-mono text-xl font-bold">
                {activeRun.metrics.avg_response_latency_ms} ms
              </p>
            </div>
          </div>

          <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 dark:border-slate-800 dark:bg-slate-800/60">
                  <th className="p-3 font-semibold">Question</th>
                  <th className="p-3 font-semibold">Sources</th>
                  <th className="p-3 font-semibold">Prec</th>
                  <th className="p-3 font-semibold">Recall</th>
                  <th className="p-3 font-semibold">Rel</th>
                  <th className="p-3 font-semibold">Faith</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                {activeRun.details.map((row, idx) => (
                  <tr key={idx} className="align-top">
                    <td className="max-w-md p-3">
                      <p className="font-medium text-slate-900 dark:text-slate-100">
                        {row.question}
                      </p>
                      <p className="mt-1 line-clamp-2 text-[11px] text-slate-500">
                        {row.generated_answer}
                      </p>
                    </td>
                    <td className="p-3 font-mono text-[11px] text-slate-600 dark:text-slate-400">
                      {row.retrieved_sources.join(", ") || "—"}
                    </td>
                    <td className="p-3 font-mono">{(row.context_precision * 100).toFixed(0)}%</td>
                    <td className="p-3 font-mono">{(row.context_recall * 100).toFixed(0)}%</td>
                    <td className="p-3 font-mono">{(row.answer_relevance * 100).toFixed(0)}%</td>
                    <td className="p-3 font-mono">{(row.faithfulness * 100).toFixed(0)}%</td>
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
