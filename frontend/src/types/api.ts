export type DocumentStatus = "pending" | "processing" | "extracted" | "indexed" | "failed";

export interface GeminiStatus {
  configured: boolean;
  model: string;
  base_url: string;
}

export interface SystemInfo {
  app_name: string;
  version: string;
  environment: string;
  database_dialect: string;
  llm_provider: string;
  embedding_model: string;
  chunk_size: number;
  chunk_overlap: number;
  default_top_k: number;
  max_upload_size_mb: number;
  total_documents: number;
  indexed_documents: number;
  total_collections: number;
  gemini: GeminiStatus;
}

export interface CollectionItem {
  id: string;
  name: string;
  description: string | null;
  document_count: number;
  created_at: string;
  updated_at: string;
}

export interface DocumentItem {
  id: string;
  filename: string;
  file_hash: string;
  file_size_bytes: number;
  title: string | null;
  authors: string | null;
  publication_year: number | null;
  abstract: string | null;
  page_count: number | null;
  status: DocumentStatus;
  error_message: string | null;
  chunk_count: number;
  collection_id: string | null;
  uploaded_at: string;
  indexed_at: string | null;
  updated_at: string;
}

export interface DocumentListResponse {
  total: number;
  documents: DocumentItem[];
}

export interface DocumentUploadResponse {
  documents: DocumentItem[];
  errors: Array<{ filename: string; code: string; message: string }>;
}

export interface DocumentPreviewResponse {
  document_id: string;
  filename: string;
  page_count: number;
  pages: Array<{ page_number: number; text: string }>;
}

export interface Citation {
  source_index: number;
  document_id: string;
  document_name: string;
  title: string | null;
  page_number: number;
  chunk_id: string;
  score: number;
  passage: string;
}

export interface RetrievalOptions {
  top_k?: number;
  use_hybrid: boolean;
  use_mmr: boolean;
  use_multi_query: boolean;
  use_query_rewrite: boolean;
  use_reranker: boolean;
  use_context_compression: boolean;
  min_confidence_score: number;
  publication_year?: number | null;
}

export interface ChatResponse {
  session_id: string;
  message_id: string;
  answer: string;
  citations: Citation[];
  insufficient_evidence: boolean;
  model: string | null;
  retrieval_latency_ms: number;
  generation_latency_ms: number;
  retrieval_metadata: Record<string, unknown>;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations: Citation[];
  created_at: string;
}

export interface ChatSessionSummary {
  id: string;
  title: string;
  collection_id: string | null;
  message_count: number;
  created_at: string;
  updated_at: string;
}

export interface ChatHistoryResponse {
  sessions: ChatSessionSummary[];
  active_session_id: string | null;
  messages: ChatMessage[];
}

export interface StructuredSummary {
  research_problem: string;
  research_objectives: string;
  proposed_methodology: string;
  dataset_used: string;
  key_findings: string;
  results: string;
  limitations: string;
  future_scope: string;
}

export interface SummarizeResponse {
  document_id: string;
  filename: string;
  title: string | null;
  summary: StructuredSummary;
  citations: Citation[];
  model: string | null;
  latency_ms: number;
}

export interface CompareResponse {
  papers: Array<{
    document_id: string;
    filename: string;
    title: string | null;
    authors: string | null;
    publication_year: number | null;
  }>;
  table: Array<{
    dimension: string;
    cells: Array<{
      document_id: string;
      stated_in_paper: string;
      page_references: number[];
    }>;
    ai_interpretation: string;
  }>;
  overall_ai_interpretation: string;
  citations: Citation[];
  model: string | null;
  latency_ms: number;
}

export interface EvaluationQuestionResult {
  question: string;
  expected_answer: string;
  generated_answer: string;
  retrieved_sources: string[];
  context_precision: number;
  context_recall: number;
  answer_relevance: number;
  faithfulness: number;
  retrieval_latency_ms: number;
  response_latency_ms: number;
}

export interface EvaluationRun {
  id: string;
  dataset_name: string;
  model_name: string;
  embedding_model: string;
  metrics: {
    context_precision: number;
    context_recall: number;
    answer_relevance: number;
    faithfulness: number;
    avg_retrieval_latency_ms: number;
    avg_response_latency_ms: number;
    total_questions: number;
    llm_mode: string;
  };
  details: EvaluationQuestionResult[];
  created_at: string;
}

export type NavSection =
  | "dashboard"
  | "papers"
  | "collections"
  | "chat"
  | "compare"
  | "summaries"
  | "evaluation"
  | "settings";
