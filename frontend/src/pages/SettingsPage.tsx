import React from "react";
import { Moon, RefreshCw, Sun } from "lucide-react";
import type { SystemInfo } from "../types/api";

interface SettingsPageProps {
  systemInfo: SystemInfo | null;
  darkMode: boolean;
  onToggleTheme: () => void;
  onRefreshSystem: () => Promise<void>;
}

export const SettingsPage: React.FC<SettingsPageProps> = ({
  systemInfo,
  darkMode,
  onToggleTheme,
  onRefreshSystem,
}) => {
  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Settings & System Status</h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Inspect active RAG pipeline configuration, database dialect, and Gemini API status.
          </p>
        </div>
        <button
          onClick={onRefreshSystem}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:hover:bg-slate-800"
        >
          <RefreshCw className="h-3.5 w-3.5" /> Refresh Status
        </button>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold">Appearance</h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Switch between light and dark academic workspace themes.
            </p>
          </div>
          <button
            onClick={onToggleTheme}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-200 px-3.5 py-2 text-xs font-medium dark:border-slate-700"
          >
            {darkMode ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            {darkMode ? "Switch to Light Mode" : "Switch to Dark Mode"}
          </button>
        </div>
      </div>

      {systemInfo && (
        <div className="grid gap-6 lg:grid-cols-2">
          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <h2 className="mb-4 text-sm font-semibold">RAG Pipeline Configuration</h2>
            <dl className="space-y-2.5 text-xs">
              <div className="flex justify-between gap-4">
                <dt className="text-slate-500">Embedding Model</dt>
                <dd className="font-mono">{systemInfo.embedding_model}</dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-slate-500">Chunk Size / Overlap</dt>
                <dd className="font-mono">
                  {systemInfo.chunk_size} / {systemInfo.chunk_overlap}
                </dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-slate-500">Default Top-K</dt>
                <dd className="font-mono">{systemInfo.default_top_k}</dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-slate-500">Database Dialect</dt>
                <dd className="font-mono uppercase">{systemInfo.database_dialect}</dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-slate-500">Max Upload Size</dt>
                <dd className="font-mono">{systemInfo.max_upload_size_mb} MB</dd>
              </div>
            </dl>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <h2 className="mb-4 text-sm font-semibold">Gemini API Inference Status</h2>
            <dl className="space-y-2.5 text-xs">
              <div className="flex justify-between gap-4">
                <dt className="text-slate-500">Provider</dt>
                <dd className="font-mono uppercase">{systemInfo.llm_provider}</dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-slate-500">API Key Status</dt>
                <dd className="font-semibold">
                  {systemInfo.gemini.configured ? "Configured" : "Not set (add GEMINI_API_KEY to .env)"}
                </dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-slate-500">Configured Model</dt>
                <dd className="font-mono">{systemInfo.gemini.model}</dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-slate-500">Endpoint</dt>
                <dd className="font-mono">{systemInfo.gemini.base_url}</dd>
              </div>
            </dl>
          </div>
        </div>
      )}
    </div>
  );
};
