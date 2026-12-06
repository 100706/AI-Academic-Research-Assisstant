import React, { useEffect, useState } from "react";
import {
  AlertCircle,
  MessageSquarePlus,
  Send,
  SlidersHorizontal,
  Trash2,
} from "lucide-react";
import { api } from "../services/api";
import type {
  ChatMessage,
  ChatSessionSummary,
  Citation,
  CollectionItem,
  DocumentItem,
  RetrievalOptions,
} from "../types/api";
import { CitationInspector } from "../components/CitationInspector";

interface ChatPageProps {
  documents: DocumentItem[];
  collections: CollectionItem[];
  defaultTopK: number;
  onSessionsChange: (sessions: ChatSessionSummary[]) => void;
}

export const ChatPage: React.FC<ChatPageProps> = ({
  documents,
  collections,
  defaultTopK,
  onSessionsChange,
}) => {
  const [sessions, setSessions] = useState<ChatSessionSummary[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [selectedCitations, setSelectedCitations] = useState<Citation[]>([]);
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);

  const [input, setInput] = useState("");
  const [collectionId, setCollectionId] = useState<string>("");
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [retrieval, setRetrieval] = useState<RetrievalOptions>({
    top_k: defaultTopK,
    use_hybrid: true,
    use_mmr: false,
    use_multi_query: false,
    use_query_rewrite: false,
    use_reranker: false,
    use_context_compression: false,
    min_confidence_score: 0.0,
  });

  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastMeta, setLastMeta] = useState<{
    retMs: number;
    genMs: number;
    model: string | null;
  } | null>(null);

  const loadHistory = async (sessionId?: string | null) => {
    try {
      const data = await api.getChatHistory(sessionId);
      setSessions(data.sessions);
      onSessionsChange(data.sessions);
      setActiveSessionId(data.active_session_id);
      setMessages(data.messages);
      const lastAssistant = [...data.messages]
        .reverse()
        .find((m) => m.role === "assistant" && m.citations.length > 0);
      if (lastAssistant) {
        setSelectedCitations(lastAssistant.citations);
        setActiveCitation(lastAssistant.citations[0]);
      } else {
        setSelectedCitations([]);
        setActiveCitation(null);
      }
    } catch {
      // Ignore initial empty state errors
    }
  };

  useEffect(() => {
    loadHistory();
  }, []);

  const handleNewChat = () => {
    setActiveSessionId(null);
    setMessages([]);
    setSelectedCitations([]);
    setActiveCitation(null);
    setLastMeta(null);
    setError(null);
  };

  const handleDeleteSession = async (id: string) => {
    await api.deleteChatSession(id);
    if (activeSessionId === id) {
      handleNewChat();
    }
    await loadHistory();
  };

  const toggleDocSelection = (id: string) => {
    setSelectedDocIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const handleSend = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || sending) return;

    const userText = input.trim();
    setInput("");
    setError(null);
    setSending(true);

    const optimisticUser: ChatMessage = {
      id: `temp-${Date.now()}`,
      role: "user",
      content: userText,
      citations: [],
      created_at: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, optimisticUser]);

    try {
      const res = await api.sendChat({
        message: userText,
        session_id: activeSessionId,
        document_ids: selectedDocIds.length > 0 ? selectedDocIds : null,
        collection_id: collectionId || null,
        retrieval,
      });

      setActiveSessionId(res.session_id);
      setLastMeta({
        retMs: res.retrieval_latency_ms,
        genMs: res.generation_latency_ms,
        model: res.model,
      });

      const assistantMsg: ChatMessage = {
        id: res.message_id,
        role: "assistant",
        content: res.answer,
        citations: res.citations,
        created_at: new Date().toISOString(),
      };
      setMessages((prev) => [...prev, assistantMsg]);
      setSelectedCitations(res.citations);
      setActiveCitation(res.citations[0] ?? null);

      const hist = await api.getChatHistory(res.session_id);
      setSessions(hist.sessions);
      onSessionsChange(hist.sessions);
    } catch (err) {
      setMessages((prev) => prev.filter((m) => m.id !== optimisticUser.id));
      setInput(userText);
      setError(err instanceof Error ? err.message : "Failed to generate answer");
    } finally {
      setSending(false);
    }
  };

  const indexedDocs = documents.filter((d) => d.status === "indexed");

  return (
    <div className="grid h-[calc(100vh-7.5rem)] gap-4 lg:grid-cols-12">
      {/* Left: Sessions & Scope */}
      <div className="flex flex-col gap-4 overflow-y-auto rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900 lg:col-span-3">
        <button
          onClick={handleNewChat}
          className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-3 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
        >
          <MessageSquarePlus className="h-4 w-4" />
          New Research Chat
        </button>

        <div>
          <label className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
            Collection Scope
          </label>
          <select
            value={collectionId}
            onChange={(e) => setCollectionId(e.target.value)}
            className="mt-1.5 w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-800"
          >
            <option value="">All Collections</option>
            {collections.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name}
              </option>
            ))}
          </select>
        </div>

        <div>
          <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
            Paper Filter ({selectedDocIds.length || "All"})
          </p>
          <div className="mt-1.5 max-h-36 space-y-1 overflow-y-auto pr-1">
            {indexedDocs.length === 0 ? (
              <p className="text-xs text-slate-400">No indexed papers yet.</p>
            ) : (
              indexedDocs.map((doc) => (
                <label
                  key={doc.id}
                  className="flex cursor-pointer items-center gap-2 rounded px-1.5 py-1 text-xs hover:bg-slate-50 dark:hover:bg-slate-800"
                >
                  <input
                    type="checkbox"
                    checked={selectedDocIds.includes(doc.id)}
                    onChange={() => toggleDocSelection(doc.id)}
                    className="rounded border-slate-300 text-indigo-600"
                  />
                  <span className="truncate">{doc.title || doc.filename}</span>
                </label>
              ))
            )}
          </div>
        </div>

        <div className="flex-1 overflow-y-auto border-t border-slate-200 pt-3 dark:border-slate-800">
          <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
            Saved Sessions
          </p>
          <div className="space-y-1">
            {sessions.map((s) => (
              <div
                key={s.id}
                className={`group flex items-center justify-between rounded-lg px-2.5 py-2 text-xs ${
                  activeSessionId === s.id
                    ? "bg-indigo-50 text-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300"
                    : "text-slate-600 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-slate-800"
                }`}
              >
                <button
                  onClick={() => loadHistory(s.id)}
                  className="min-w-0 flex-1 truncate text-left font-medium"
                >
                  {s.title}
                </button>
                <button
                  onClick={() => handleDeleteSession(s.id)}
                  className="ml-1 opacity-0 hover:text-rose-500 group-hover:opacity-100"
                  aria-label="Delete session"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Center: Conversation */}
      <div className="flex min-h-0 flex-col rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900 lg:col-span-5">
        <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3 dark:border-slate-800">
          <div>
            <h2 className="text-sm font-semibold">AI Research Chat</h2>
            <p className="text-[11px] text-slate-500 dark:text-slate-400">
              Answers strictly grounded in retrieved PDF excerpts
            </p>
          </div>
          <button
            onClick={() => setShowAdvanced((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium ${
              showAdvanced
                ? "border-indigo-500 bg-indigo-50 text-indigo-700 dark:bg-indigo-950/50 dark:text-indigo-300"
                : "border-slate-200 text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300"
            }`}
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            RAG Options
          </button>
        </div>

        {showAdvanced && (
          <div className="grid grid-cols-2 gap-2 border-b border-slate-200 bg-slate-50 p-3 text-xs dark:border-slate-800 dark:bg-slate-800/40">
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={retrieval.use_hybrid}
                onChange={(e) => setRetrieval((r) => ({ ...r, use_hybrid: e.target.checked }))}
              />
              Hybrid (BM25 + Vector)
            </label>
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={retrieval.use_mmr}
                onChange={(e) => setRetrieval((r) => ({ ...r, use_mmr: e.target.checked }))}
              />
              MMR Diversity
            </label>
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={retrieval.use_multi_query}
                onChange={(e) =>
                  setRetrieval((r) => ({ ...r, use_multi_query: e.target.checked }))
                }
              />
              Multi-Query RRF
            </label>
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={retrieval.use_query_rewrite}
                onChange={(e) =>
                  setRetrieval((r) => ({ ...r, use_query_rewrite: e.target.checked }))
                }
              />
              Query Rewriting
            </label>
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={retrieval.use_reranker}
                onChange={(e) => setRetrieval((r) => ({ ...r, use_reranker: e.target.checked }))}
              />
              Cross-Encoder Rerank
            </label>
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={retrieval.use_context_compression}
                onChange={(e) =>
                  setRetrieval((r) => ({ ...r, use_context_compression: e.target.checked }))
                }
              />
              Context Compression
            </label>
            <label className="flex items-center justify-between gap-2">
              <span>Top-K:</span>
              <input
                type="number"
                min={1}
                max={20}
                value={retrieval.top_k ?? defaultTopK}
                onChange={(e) =>
                  setRetrieval((r) => ({ ...r, top_k: Number(e.target.value) || defaultTopK }))
                }
                className="w-16 rounded border border-slate-300 bg-white px-2 py-0.5 dark:border-slate-700 dark:bg-slate-900"
              />
            </label>
            <label className="flex items-center justify-between gap-2">
              <span>Min Conf:</span>
              <input
                type="number"
                min={0}
                max={1}
                step={0.05}
                value={retrieval.min_confidence_score}
                onChange={(e) =>
                  setRetrieval((r) => ({
                    ...r,
                    min_confidence_score: Number(e.target.value) || 0,
                  }))
                }
                className="w-16 rounded border border-slate-300 bg-white px-2 py-0.5 dark:border-slate-700 dark:bg-slate-900"
              />
            </label>
          </div>
        )}

        <div className="flex-1 space-y-4 overflow-y-auto p-4">
          {messages.length === 0 && (
            <div className="rounded-xl border border-dashed border-slate-200 p-6 text-center text-xs text-slate-500 dark:border-slate-800 dark:text-slate-400">
              Ask a question across your indexed papers—e.g. methodologies, datasets, experimental results, limitations, or technical concepts.
            </div>
          )}

          {messages.map((msg) => (
            <div
              key={msg.id}
              className={`flex flex-col ${msg.role === "user" ? "items-end" : "items-start"}`}
            >
              <div
                className={`max-w-[90%] rounded-xl px-4 py-3 text-sm leading-relaxed ${
                  msg.role === "user"
                    ? "bg-indigo-600 text-white"
                    : "border border-slate-200 bg-slate-50 text-slate-800 dark:border-slate-800 dark:bg-slate-800/70 dark:text-slate-100"
                }`}
              >
                <p className="whitespace-pre-wrap">{msg.content}</p>
                {msg.citations.length > 0 && (
                  <div className="mt-3 flex flex-wrap gap-1.5 border-t border-slate-200/70 pt-2 dark:border-slate-700">
                    {msg.citations.map((cit) => (
                      <button
                        key={cit.chunk_id}
                        onClick={() => {
                          setSelectedCitations(msg.citations);
                          setActiveCitation(cit);
                        }}
                        className="rounded-md bg-white px-2 py-0.5 text-[11px] font-medium text-indigo-700 shadow-sm ring-1 ring-slate-200 hover:bg-indigo-50 dark:bg-slate-900 dark:text-indigo-300 dark:ring-slate-700"
                      >
                        [{cit.document_name}, p.{cit.page_number}]
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </div>
          ))}

          {sending && (
            <div className="text-xs italic text-slate-500 dark:text-slate-400">
              Retrieving passages and generating grounded response...
            </div>
          )}
        </div>

        {error && (
          <div className="mx-4 mb-2 flex items-center gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-200">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {lastMeta && (
          <div className="flex items-center justify-between border-t border-slate-100 px-4 py-1.5 font-mono text-[10px] text-slate-400 dark:border-slate-800">
            <span>Model: {lastMeta.model || "fallback"}</span>
            <span>
              Retrieval: {lastMeta.retMs}ms · Generation: {lastMeta.genMs}ms
            </span>
          </div>
        )}

        <form
          onSubmit={handleSend}
          className="flex items-center gap-2 border-t border-slate-200 p-3 dark:border-slate-800"
        >
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a research question..."
            className="flex-1 rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2 text-sm focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-800"
          />
          <button
            type="submit"
            disabled={sending || !input.trim()}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
          >
            <Send className="h-4 w-4" />
            Ask
          </button>
        </form>
      </div>

      {/* Right: Citations Inspector */}
      <div className="min-h-0 lg:col-span-4">
        <CitationInspector
          citations={selectedCitations}
          selectedCitation={activeCitation}
          onSelect={setActiveCitation}
        />
      </div>
    </div>
  );
};
