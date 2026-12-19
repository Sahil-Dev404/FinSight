import { useCallback, useEffect, useState } from "react";
import { AlertCircle, FolderOpen, MessageSquare } from "lucide-react";
import { ChatInterface } from "./components/ChatInterface";
import { DocumentUpload } from "./components/DocumentUpload";
import { Sidebar } from "./components/Sidebar";
import { APIClientError, apiClient } from "./services/apiClient";
import type { DocumentInfo, HealthResponse, ResearchFilters, UIMessage } from "./types/api";

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<"assistant" | "documents">("assistant");

  const [filters, setFilters] = useState<ResearchFilters>({
    company_name: null,
    financial_year: null,
    document_type: null,
    top_k: 5,
  });

  const [messages, setMessages] = useState<UIMessage[]>([]);
  const [sessionId, setSessionId] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    try {
      const [healthRes, docsRes] = await Promise.all([
        apiClient.checkHealth(),
        apiClient.listDocuments(),
      ]);
      setHealth(healthRes);
      setDocuments(docsRes.documents);
      setBackendError(null);
    } catch (err) {
      setHealth(null);
      setBackendError(
        err instanceof APIClientError
          ? err.message
          : "Cannot reach FinSight FastAPI backend."
      );
    }
  }, []);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  async function handleClearConversation() {
    if (sessionId) {
      try {
        await apiClient.clearChatHistory(sessionId);
      } catch {
        // Clear local UI state even if backend session cleanup fails.
      }
    }
    setMessages([]);
    setSessionId(null);
  }

  const uploadedCount = documents.length;
  const processedCount = documents.filter((d) => d.status === "processed").length;
  const totalChunks = documents.reduce((sum, d) => sum + (d.total_chunks || 0), 0);
  const companiesCount = new Set(
    documents.map((d) => d.company_name.trim()).filter(Boolean)
  ).size;

  return (
    <div className="app-shell">
      <Sidebar
        health={health}
        documents={documents}
        filters={filters}
        onFiltersChange={setFilters}
        onClearConversation={() => void handleClearConversation()}
      />

      <main className="main-content">
        {backendError && (
          <div className="alert alert-error">
            <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
            <span>{backendError}</span>
          </div>
        )}

        <header className="page-header">
          <h2>FinSight Financial Research Assistant</h2>
          <p>
            Analyze corporate annual reports, quarterly filings, and earnings transcripts with
            grounded answers and verifiable page citations.
          </p>
        </header>

        <section className="metrics-grid" aria-label="Workspace Metrics">
          <div className="metric-card">
            <div className="metric-label">Uploaded Documents</div>
            <div className="metric-value">{uploadedCount}</div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Processed Documents</div>
            <div className="metric-value">{processedCount}</div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Indexed Vector Chunks</div>
            <div className="metric-value">{totalChunks}</div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Companies Covered</div>
            <div className="metric-value">{companiesCount}</div>
          </div>
        </section>

        <nav className="tabs-bar" aria-label="Workspace Views">
          <button
            type="button"
            className={`tab-btn ${activeTab === "assistant" ? "active" : ""}`}
            onClick={() => setActiveTab("assistant")}
          >
            <MessageSquare size={16} />
            AI Research Assistant
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "documents" ? "active" : ""}`}
            onClick={() => setActiveTab("documents")}
          >
            <FolderOpen size={16} />
            Document Management
          </button>
        </nav>

        {activeTab === "assistant" ? (
          <ChatInterface
            documents={documents}
            filters={filters}
            messages={messages}
            sessionId={sessionId}
            onMessagesChange={setMessages}
            onSessionIdChange={setSessionId}
          />
        ) : (
          <DocumentUpload documents={documents} onRefresh={loadData} />
        )}
      </main>
    </div>
  );
}
