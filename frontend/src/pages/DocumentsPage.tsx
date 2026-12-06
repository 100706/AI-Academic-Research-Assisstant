import React, { useRef, useState } from "react";
import {
  Database,
  Eye,
  FileUp,
  RefreshCw,
  Trash2,
  X,
} from "lucide-react";
import { api } from "../services/api";
import type {
  CollectionItem,
  DocumentItem,
  DocumentPreviewResponse,
} from "../types/api";
import { StatusBadge } from "../components/StatusBadge";

interface DocumentsPageProps {
  documents: DocumentItem[];
  collections: CollectionItem[];
  onRefresh: () => Promise<void>;
}

export const DocumentsPage: React.FC<DocumentsPageProps> = ({
  documents,
  collections,
  onRefresh,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedCollection, setSelectedCollection] = useState<string>("");
  const [filterCollection, setFilterCollection] = useState<string>("");
  const [uploading, setUploading] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [preview, setPreview] = useState<DocumentPreviewResponse | null>(null);

  const handleUploadFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setUploading(true);
    setError(null);
    setNotice(null);
    try {
      const res = await api.uploadDocuments(
        Array.from(files),
        selectedCollection || null
      );
      if (res.errors.length > 0) {
        setError(res.errors.map((e) => `${e.filename}: ${e.message}`).join(" | "));
      }
      if (res.documents.length > 0) {
        setNotice(
          `Uploaded and indexed ${res.documents.length} paper${res.documents.length === 1 ? "" : "s"}.`
        );
      }
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleLoadSamples = async () => {
    setUploading(true);
    setError(null);
    setNotice(null);
    try {
      const res = await api.loadSamplePapers();
      setNotice(`Loaded ${res.documents.length} sample research paper(s).`);
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load sample papers");
    } finally {
      setUploading(false);
    }
  };

  const handleReindex = async (docId: string) => {
    setBusyId(docId);
    setError(null);
    try {
      await api.reindexDocument(docId);
      setNotice("Document re-indexed successfully.");
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Re-indexing failed");
    } finally {
      setBusyId(null);
    }
  };

  const handleDelete = async (docId: string) => {
    setBusyId(docId);
    setError(null);
    try {
      await api.deleteDocument(docId);
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed");
    } finally {
      setBusyId(null);
    }
  };

  const handleCollectionChange = async (docId: string, colId: string) => {
    setBusyId(docId);
    setError(null);
    try {
      await api.updateDocumentCollection(docId, colId || null);
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update collection");
    } finally {
      setBusyId(null);
    }
  };

  const handlePreview = async (docId: string) => {
    setError(null);
    try {
      const data = await api.getDocumentPreview(docId);
      setPreview(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load preview");
    }
  };

  const visibleDocs = filterCollection
    ? documents.filter((d) => d.collection_id === filterCollection)
    : documents;

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">My Research Papers</h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Upload PDF papers, inspect extracted metadata, assign collections, and manage vector indexing.
          </p>
        </div>
        <button
          onClick={handleLoadSamples}
          disabled={uploading}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
        >
          <Database className="h-4 w-4 text-indigo-600" />
          Load Sample Papers
        </button>
      </div>

      <div className="rounded-xl border border-dashed border-slate-300 bg-white p-6 dark:border-slate-700 dark:bg-slate-900">
        <div className="flex flex-col items-center justify-between gap-4 sm:flex-row">
          <div className="flex items-center gap-3">
            <div className="flex h-11 w-11 items-center justify-center rounded-lg bg-indigo-50 text-indigo-600 dark:bg-indigo-950 dark:text-indigo-300">
              <FileUp className="h-5 w-5" />
            </div>
            <div>
              <p className="text-sm font-semibold">Upload Research Papers (PDF)</p>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Supports multi-file upload, duplicate detection, and automatic ChromaDB indexing.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              value={selectedCollection}
              onChange={(e) => setSelectedCollection(e.target.value)}
              className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-800"
              aria-label="Target collection for upload"
            >
              <option value="">No collection</option>
              {collections.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </select>
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,application/pdf"
              multiple
              onChange={(e) => handleUploadFiles(e.target.files)}
              className="hidden"
            />
            <button
              onClick={() => fileInputRef.current?.click()}
              disabled={uploading}
              className="rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
            >
              {uploading ? "Processing PDFs..." : "Select PDF Files"}
            </button>
          </div>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-200">
          {error}
        </div>
      )}
      {notice && (
        <div className="rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800 dark:border-emerald-900/60 dark:bg-emerald-950/40 dark:text-emerald-200">
          {notice}
        </div>
      )}

      <div className="flex items-center justify-between">
        <p className="text-sm font-medium text-slate-600 dark:text-slate-400">
          Showing {visibleDocs.length} paper{visibleDocs.length === 1 ? "" : "s"}
        </p>
        <select
          value={filterCollection}
          onChange={(e) => setFilterCollection(e.target.value)}
          className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-900"
          aria-label="Filter papers by collection"
        >
          <option value="">All Collections</option>
          {collections.map((c) => (
            <option key={c.id} value={c.id}>
              {c.name}
            </option>
          ))}
        </select>
      </div>

      {visibleDocs.length === 0 ? (
        <div className="rounded-xl border border-slate-200 bg-white p-10 text-center text-sm text-slate-500 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
          No papers found in this view.
        </div>
      ) : (
        <div className="grid gap-4">
          {visibleDocs.map((doc) => (
            <div
              key={doc.id}
              className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900"
            >
              <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-start">
                <div className="min-w-0 flex-1 space-y-1.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                      {doc.title || doc.filename}
                    </h3>
                    <StatusBadge status={doc.status} />
                  </div>
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    <span className="font-mono">{doc.filename}</span>
                    {doc.authors ? ` · ${doc.authors}` : ""}
                    {doc.publication_year ? ` · ${doc.publication_year}` : ""}
                    {` · ${doc.page_count ?? 0} pages · ${doc.chunk_count} chunks`}
                  </p>
                  {doc.abstract && (
                    <p className="line-clamp-2 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
                      {doc.abstract}
                    </p>
                  )}
                  {doc.error_message && (
                    <p className="text-xs text-rose-600 dark:text-rose-400">
                      Error: {doc.error_message}
                    </p>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <select
                    value={doc.collection_id || ""}
                    onChange={(e) => handleCollectionChange(doc.id, e.target.value)}
                    disabled={busyId === doc.id}
                    className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-800"
                    aria-label="Assign collection"
                  >
                    <option value="">Unassigned</option>
                    {collections.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.name}
                      </option>
                    ))}
                  </select>
                  <button
                    onClick={() => handlePreview(doc.id)}
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800"
                  >
                    <Eye className="h-3.5 w-3.5" /> Preview
                  </button>
                  <button
                    onClick={() => handleReindex(doc.id)}
                    disabled={busyId === doc.id}
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium hover:bg-slate-50 disabled:opacity-50 dark:border-slate-700 dark:hover:bg-slate-800"
                  >
                    <RefreshCw className="h-3.5 w-3.5" /> Re-index
                  </button>
                  <button
                    onClick={() => handleDelete(doc.id)}
                    disabled={busyId === doc.id}
                    className="inline-flex items-center gap-1 rounded-lg border border-rose-200 px-2.5 py-1.5 text-xs font-medium text-rose-600 hover:bg-rose-50 disabled:opacity-50 dark:border-rose-900/60 dark:text-rose-400 dark:hover:bg-rose-950/40"
                  >
                    <Trash2 className="h-3.5 w-3.5" /> Delete
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

      {preview && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 p-4">
          <div className="flex max-h-[85vh] w-full max-w-3xl flex-col rounded-xl border border-slate-200 bg-white shadow-xl dark:border-slate-800 dark:bg-slate-900">
            <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4 dark:border-slate-800">
              <div>
                <h3 className="text-base font-semibold">{preview.filename}</h3>
                <p className="text-xs text-slate-500">
                  {preview.page_count} extracted page{preview.page_count === 1 ? "" : "s"}
                </p>
              </div>
              <button
                onClick={() => setPreview(null)}
                className="rounded-md p-1 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <div className="flex-1 space-y-4 overflow-y-auto p-5">
              {preview.pages.map((p) => (
                <div
                  key={p.page_number}
                  className="rounded-lg border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-slate-950"
                >
                  <p className="mb-2 font-mono text-xs font-semibold text-indigo-600 dark:text-indigo-400">
                    Page {p.page_number}
                  </p>
                  <p className="whitespace-pre-wrap text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                    {p.text || "(Empty page)"}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
