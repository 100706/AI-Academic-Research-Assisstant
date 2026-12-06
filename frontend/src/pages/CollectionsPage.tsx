import React, { useState } from "react";
import { FolderPlus, Trash2 } from "lucide-react";
import { api } from "../services/api";
import type { CollectionItem, DocumentItem } from "../types/api";

interface CollectionsPageProps {
  collections: CollectionItem[];
  documents: DocumentItem[];
  onRefresh: () => Promise<void>;
}

export const CollectionsPage: React.FC<CollectionsPageProps> = ({
  collections,
  documents,
  onRefresh,
}) => {
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim()) return;
    setCreating(true);
    setError(null);
    try {
      await api.createCollection(name.trim(), description.trim());
      setName("");
      setDescription("");
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create collection");
    } finally {
      setCreating(false);
    }
  };

  const handleDelete = async (id: string) => {
    setError(null);
    try {
      await api.deleteCollection(id);
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete collection");
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Research Collections</h1>
        <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
          Organize papers into topic collections for scoped semantic & hybrid retrieval.
        </p>
      </div>

      <form
        onSubmit={handleCreate}
        className="grid gap-3 rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900 sm:grid-cols-3"
      >
        <input
          type="text"
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="Collection name (e.g., RAG Architectures)"
          className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
          required
        />
        <input
          type="text"
          value={description}
          onChange={(e) => setDescription(e.target.value)}
          placeholder="Optional description"
          className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
        />
        <button
          type="submit"
          disabled={creating}
          className="inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
        >
          <FolderPlus className="h-4 w-4" />
          {creating ? "Creating..." : "Create Collection"}
        </button>
      </form>

      {error && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-200">
          {error}
        </div>
      )}

      {collections.length === 0 ? (
        <div className="rounded-xl border border-slate-200 bg-white p-10 text-center text-sm text-slate-500 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
          No collections yet. Create one above to start organizing your papers.
        </div>
      ) : (
        <div className="grid gap-4 md:grid-cols-2">
          {collections.map((col) => {
            const members = documents.filter((d) => d.collection_id === col.id);
            return (
              <div
                key={col.id}
                className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900"
              >
                <div>
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <h3 className="text-base font-semibold">{col.name}</h3>
                      {col.description && (
                        <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                          {col.description}
                        </p>
                      )}
                    </div>
                    <button
                      onClick={() => handleDelete(col.id)}
                      className="rounded-md p-1.5 text-slate-400 hover:bg-rose-50 hover:text-rose-600 dark:hover:bg-rose-950/40"
                      aria-label={`Delete ${col.name}`}
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>

                  <div className="mt-4">
                    <p className="mb-2 text-xs font-medium text-slate-500 dark:text-slate-400">
                      {col.document_count} Paper{col.document_count === 1 ? "" : "s"}
                    </p>
                    {members.length > 0 && (
                      <ul className="space-y-1 text-xs text-slate-600 dark:text-slate-300">
                        {members.slice(0, 4).map((m) => (
                          <li key={m.id} className="truncate">
                            • {m.title || m.filename}
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
