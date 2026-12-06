import React from "react";
import {
  AlertTriangle,
  ArrowRight,
  Database,
  FileCheck2,
  Files,
  FolderKanban,
  MessageSquareText,
  Upload,
} from "lucide-react";
import type {
  ChatSessionSummary,
  CollectionItem,
  DocumentItem,
  NavSection,
  SystemInfo,
} from "../types/api";
import { StatusBadge } from "../components/StatusBadge";

interface DashboardPageProps {
  systemInfo: SystemInfo | null;
  documents: DocumentItem[];
  collections: CollectionItem[];
  sessions: ChatSessionSummary[];
  loading: boolean;
  onNavigate: (section: NavSection) => void;
  onLoadSamples: () => Promise<void>;
  loadingSamples: boolean;
}

export const DashboardPage: React.FC<DashboardPageProps> = ({
  systemInfo,
  documents,
  collections,
  sessions,
  loading,
  onNavigate,
  onLoadSamples,
  loadingSamples,
}) => {
  const totalPapers = systemInfo?.total_documents ?? documents.length;
  const indexedPapers =
    systemInfo?.indexed_documents ??
    documents.filter((d) => d.status === "indexed").length;

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-slate-100">
            Research Dashboard
          </h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Grounded academic analysis across your uploaded PDFs, collections, and local RAG pipeline.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            onClick={onLoadSamples}
            disabled={loadingSamples}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            <Database className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
            {loadingSamples ? "Loading Samples..." : "Load Sample Papers"}
          </button>
          <button
            onClick={() => onNavigate("papers")}
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-3.5 py-2 text-sm font-medium text-white hover:bg-indigo-700"
          >
            <Upload className="h-4 w-4" />
            Upload PDFs
          </button>
        </div>
      </div>

      {systemInfo && !systemInfo.gemini.configured && (
        <div className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900 dark:border-amber-900/60 dark:bg-amber-950/40 dark:text-amber-200">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600 dark:text-amber-400" />
          <div>
            <p className="font-semibold">Gemini API key is not configured</p>
            <p className="mt-0.5 text-xs opacity-90">
              Document upload, chunking, ChromaDB indexing, and retrieval work immediately. To enable LLM chat, summaries, and comparison, set{" "}
              <code className="font-mono">GEMINI_API_KEY</code> in <code className="font-mono">.env</code> and restart the backend server.
            </p>
          </div>
        </div>
      )}

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between text-slate-500 dark:text-slate-400">
            <span className="text-xs font-medium uppercase tracking-wider">Uploaded Papers</span>
            <Files className="h-4 w-4 text-indigo-500" />
          </div>
          <p className="mt-2 text-3xl font-bold">{loading ? "—" : totalPapers}</p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            PDFs stored & validated
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between text-slate-500 dark:text-slate-400">
            <span className="text-xs font-medium uppercase tracking-wider">Indexed Documents</span>
            <FileCheck2 className="h-4 w-4 text-emerald-500" />
          </div>
          <p className="mt-2 text-3xl font-bold">{loading ? "—" : indexedPapers}</p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Embedded in ChromaDB
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between text-slate-500 dark:text-slate-400">
            <span className="text-xs font-medium uppercase tracking-wider">Collections</span>
            <FolderKanban className="h-4 w-4 text-violet-500" />
          </div>
          <p className="mt-2 text-3xl font-bold">{loading ? "—" : collections.length}</p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Organized topic groups
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between text-slate-500 dark:text-slate-400">
            <span className="text-xs font-medium uppercase tracking-wider">Chat Threads</span>
            <MessageSquareText className="h-4 w-4 text-sky-500" />
          </div>
          <p className="mt-2 text-3xl font-bold">{loading ? "—" : sessions.length}</p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Saved research sessions
          </p>
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900 lg:col-span-2">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="text-base font-semibold">Recent Research Activity</h2>
            <button
              onClick={() => onNavigate("papers")}
              className="inline-flex items-center gap-1 text-xs font-medium text-indigo-600 hover:text-indigo-500 dark:text-indigo-400"
            >
              View all papers <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
          {documents.length === 0 ? (
            <div className="rounded-lg border border-dashed border-slate-200 p-8 text-center text-sm text-slate-500 dark:border-slate-800 dark:text-slate-400">
              No research papers uploaded yet. Upload PDFs or click{" "}
              <strong>Load Sample Papers</strong> to explore the RAG pipeline.
            </div>
          ) : (
            <div className="divide-y divide-slate-100 dark:divide-slate-800">
              {documents.slice(0, 5).map((doc) => (
                <div
                  key={doc.id}
                  className="flex items-center justify-between gap-4 py-3 first:pt-0 last:pb-0"
                >
                  <div className="min-w-0">
                    <p className="truncate text-sm font-medium text-slate-900 dark:text-slate-100">
                      {doc.title || doc.filename}
                    </p>
                    <p className="mt-0.5 truncate text-xs text-slate-500 dark:text-slate-400">
                      {doc.filename} · {doc.page_count ?? "?"} pages · {doc.chunk_count} chunks
                    </p>
                  </div>
                  <StatusBadge status={doc.status} />
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="space-y-4">
          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="text-base font-semibold">Research Collections</h2>
              <button
                onClick={() => onNavigate("collections")}
                className="text-xs font-medium text-indigo-600 dark:text-indigo-400"
              >
                Manage
              </button>
            </div>
            {collections.length === 0 ? (
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Create collections to scope retrieval and organize literature reviews.
              </p>
            ) : (
              <ul className="space-y-2">
                {collections.slice(0, 4).map((col) => (
                  <li
                    key={col.id}
                    className="flex items-center justify-between rounded-lg bg-slate-50 px-3 py-2 text-xs dark:bg-slate-800/60"
                  >
                    <span className="truncate font-medium">{col.name}</span>
                    <span className="rounded bg-white px-2 py-0.5 font-mono text-[11px] text-slate-600 dark:bg-slate-900 dark:text-slate-300">
                      {col.document_count}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </div>

          <div className="rounded-xl border border-indigo-200 bg-indigo-50/70 p-5 dark:border-indigo-900/50 dark:bg-indigo-950/30">
            <h2 className="text-sm font-semibold text-indigo-950 dark:text-indigo-200">
              Quick Actions
            </h2>
            <div className="mt-3 space-y-2">
              <button
                onClick={() => onNavigate("chat")}
                className="flex w-full items-center justify-between rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-indigo-700"
              >
                <span>Start AI Research Chat</span>
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
              <button
                onClick={() => onNavigate("compare")}
                className="flex w-full items-center justify-between rounded-lg border border-indigo-200 bg-white px-3.5 py-2 text-xs font-medium text-indigo-800 hover:bg-indigo-50 dark:border-indigo-800 dark:bg-slate-900 dark:text-indigo-300"
              >
                <span>Compare Papers Side-by-Side</span>
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
              <button
                onClick={() => onNavigate("evaluation")}
                className="flex w-full items-center justify-between rounded-lg border border-indigo-200 bg-white px-3.5 py-2 text-xs font-medium text-indigo-800 hover:bg-indigo-50 dark:border-indigo-800 dark:bg-slate-900 dark:text-indigo-300"
              >
                <span>Run RAG Evaluation</span>
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
