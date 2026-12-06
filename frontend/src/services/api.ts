import type {
  ChatHistoryResponse,
  ChatResponse,
  CollectionItem,
  CompareResponse,
  DocumentItem,
  DocumentListResponse,
  DocumentPreviewResponse,
  DocumentUploadResponse,
  EvaluationRun,
  RetrievalOptions,
  SummarizeResponse,
  SystemInfo,
} from "../types/api";

const API_BASE =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, "") ||
  "/api";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const payload = await response.json();
      message = payload?.error?.message || payload?.detail || message;
    } catch {
      // Keep fallback message
    }
    throw new Error(message);
  }
  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

export const api = {
  getSystemInfo: () => request<SystemInfo>("/system/info"),

  listDocuments: (params?: { collection_id?: string; status?: string }) => {
    const query = new URLSearchParams();
    if (params?.collection_id) query.set("collection_id", params.collection_id);
    if (params?.status) query.set("status", params.status);
    const qs = query.toString();
    return request<DocumentListResponse>(`/documents${qs ? `?${qs}` : ""}`);
  },

  uploadDocuments: (files: File[], collectionId?: string | null) => {
    const form = new FormData();
    files.forEach((f) => form.append("files", f));
    if (collectionId) form.append("collection_id", collectionId);
    return request<DocumentUploadResponse>("/documents/upload", {
      method: "POST",
      body: form,
    });
  },

  loadSamplePapers: () =>
    request<DocumentUploadResponse>("/documents/samples", { method: "POST" }),

  getDocumentPreview: (documentId: string) =>
    request<DocumentPreviewResponse>(`/documents/${documentId}/preview`),

  updateDocumentCollection: (documentId: string, collectionId: string | null) =>
    request<DocumentItem>(`/documents/${documentId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ collection_id: collectionId }),
    }),

  reindexDocument: (
    documentId: string,
    options?: { chunk_size?: number; chunk_overlap?: number }
  ) =>
    request<DocumentItem>(`/documents/${documentId}/reindex`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(options || {}),
    }),

  deleteDocument: (documentId: string) =>
    request<void>(`/documents/${documentId}`, { method: "DELETE" }),

  listCollections: () => request<CollectionItem[]>("/collections"),

  createCollection: (name: string, description?: string) =>
    request<CollectionItem>("/collections", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, description: description || null }),
    }),

  deleteCollection: (collectionId: string) =>
    request<void>(`/collections/${collectionId}`, { method: "DELETE" }),

  sendChat: (payload: {
    message: string;
    session_id?: string | null;
    document_ids?: string[] | null;
    collection_id?: string | null;
    model?: string | null;
    retrieval: RetrievalOptions;
  }) =>
    request<ChatResponse>("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  getChatHistory: (sessionId?: string | null) =>
    request<ChatHistoryResponse>(
      `/chat/history${sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : ""}`
    ),

  deleteChatSession: (sessionId: string) =>
    request<void>(`/chat/sessions/${sessionId}`, { method: "DELETE" }),

  summarizePaper: (documentId: string, model?: string | null) =>
    request<SummarizeResponse>("/research/summarize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ document_id: documentId, model: model || null }),
    }),

  comparePapers: (documentIds: string[], focusTopic?: string, model?: string | null) =>
    request<CompareResponse>("/research/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        document_ids: documentIds,
        focus_topic: focusTopic || null,
        model: model || null,
      }),
    }),

  runEvaluation: (options: {
    top_k: number;
    use_hybrid: boolean;
    use_mmr: boolean;
    use_reranker: boolean;
    model?: string | null;
  }) =>
    request<EvaluationRun>("/evaluation/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(options),
    }),

  getEvaluationResults: () => request<EvaluationRun[]>("/evaluation/results"),
};
