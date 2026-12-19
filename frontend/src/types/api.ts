export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  vectorstore_chunks: number;
  vectorstore_documents: number;
  gemini_configured: boolean;
}

export interface DocumentInfo {
  document_id: string;
  document_name: string;
  source_filename: string;
  company_name: string;
  financial_year: string;
  document_type: string;
  file_size_bytes: number;
  total_pages: number;
  total_chunks: number;
  status: string;
  created_at: string;
}

export interface DocumentListResponse {
  total: number;
  documents: DocumentInfo[];
}

export interface DocumentUploadResponse {
  message: string;
  document: DocumentInfo;
}

export interface DocumentDeleteResponse {
  message: string;
  document_id: string;
  deleted_vectors: number;
}

export interface SourceCitation {
  document_id: string;
  document_name: string;
  source_filename: string;
  company_name: string;
  financial_year: string;
  document_type: string;
  page_number: number;
  chunk_id: string;
  similarity_score: number | null;
  excerpt: string;
}

export interface RetrievedContextItem {
  chunk_id: string;
  document_id: string;
  document_name: string;
  company_name: string;
  financial_year: string;
  page_number: number;
  similarity_score: number | null;
  content: string;
}

export interface ChatRequestPayload {
  question: string;
  session_id?: string | null;
  chat_history?: Array<{ role: "user" | "assistant"; content: string }>;
  top_k?: number;
  company_name?: string | null;
  financial_year?: string | null;
  document_type?: string | null;
  document_id?: string | null;
}

export interface ChatResponse {
  session_id: string;
  question: string;
  standalone_query: string;
  answer: string;
  citations: SourceCitation[];
  retrieved_contexts: RetrievedContextItem[];
  has_verifiable_citation: boolean;
  citation_warning: string | null;
  retrieval_latency_ms: number;
  total_latency_ms: number;
  model_name: string;
}

export interface UIMessage {
  role: "user" | "assistant";
  content: string;
  citations?: SourceCitation[];
  retrieved_contexts?: RetrievedContextItem[];
  citation_warning?: string | null;
  retrieval_latency_ms?: number;
  total_latency_ms?: number;
  model_name?: string;
}

export interface ResearchFilters {
  company_name: string | null;
  financial_year: string | null;
  document_type: string | null;
  top_k: number;
}
