import { useState, type FormEvent } from "react";
import Markdown from "react-markdown";
import { AlertCircle, AlertTriangle, ChevronDown, Info, Loader2, Send } from "lucide-react";
import { APIClientError, apiClient } from "../services/apiClient";
import type { DocumentInfo, ResearchFilters, UIMessage } from "../types/api";

interface ChatInterfaceProps {
  documents: DocumentInfo[];
  filters: ResearchFilters;
  messages: UIMessage[];
  sessionId: string | null;
  onMessagesChange: (next: UIMessage[]) => void;
  onSessionIdChange: (next: string | null) => void;
}

export function ChatInterface({
  documents,
  filters,
  messages,
  sessionId,
  onMessagesChange,
  onSessionIdChange,
}: ChatInterfaceProps) {
  const [input, setInput] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const activeFilters = [
    filters.company_name ? `Company: ${filters.company_name}` : null,
    filters.financial_year ? `Financial Year: ${filters.financial_year}` : null,
    filters.document_type ? `Document Type: ${filters.document_type}` : null,
  ].filter(Boolean) as string[];

  async function handleSend(event: FormEvent) {
    event.preventDefault();
    const question = input.trim();
    if (!question || isSending) return;

    const historyPayload = messages.map((m) => ({
      role: m.role,
      content: m.content,
    }));

    const userMsg: UIMessage = { role: "user", content: question };
    const withUser = [...messages, userMsg];
    onMessagesChange(withUser);
    setInput("");
    setErrorMsg(null);
    setIsSending(true);

    try {
      const response = await apiClient.sendChatMessage({
        question,
        session_id: sessionId,
        chat_history: historyPayload,
        top_k: filters.top_k,
        company_name: filters.company_name,
        financial_year: filters.financial_year,
        document_type: filters.document_type,
      });

      onSessionIdChange(response.session_id);
      const assistantMsg: UIMessage = {
        role: "assistant",
        content: response.answer,
        citations: response.citations,
        retrieved_contexts: response.retrieved_contexts,
        citation_warning: response.citation_warning,
        retrieval_latency_ms: response.retrieval_latency_ms,
        total_latency_ms: response.total_latency_ms,
        model_name: response.model_name,
      };
      onMessagesChange([...withUser, assistantMsg]);
    } catch (err) {
      const msg =
        err instanceof APIClientError ? err.message : "Failed to get response from backend.";
      setErrorMsg(msg);
    } finally {
      setIsSending(false);
    }
  }

  return (
    <div>
      <h3 className="section-title">AI Financial Research Assistant</h3>

      {activeFilters.length > 0 && (
        <div className="alert alert-info">
          <Info size={16} style={{ flexShrink: 0, marginTop: 2 }} />
          <span>Active Filters — {activeFilters.join(" | ")}</span>
        </div>
      )}

      {documents.length === 0 && (
        <div className="alert alert-info">
          <Info size={16} style={{ flexShrink: 0, marginTop: 2 }} />
          <span>
            Upload at least one financial PDF in <strong>Document Management</strong> before
            asking questions.
          </span>
        </div>
      )}

      {errorMsg && (
        <div className="alert alert-error">
          <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
          <span>{errorMsg}</span>
        </div>
      )}

      <div className="chat-messages">
        {messages.map((msg, idx) => (
          <div key={idx} className={`chat-row ${msg.role}`}>
            <div className={`chat-avatar ${msg.role}`}>
              {msg.role === "user" ? "U" : "AI"}
            </div>

            <div className="chat-body">
              <div className="chat-markdown">
                <Markdown>{msg.content}</Markdown>
              </div>

              {msg.role === "assistant" && (
                <>
                  {typeof msg.total_latency_ms === "number" && (
                    <div className="chat-latency">
                      Retrieval: <span className="code-pill">{msg.retrieval_latency_ms?.toFixed(1)} ms</span> ·
                      Total: <span className="code-pill">{msg.total_latency_ms.toFixed(1)} ms</span> ·
                      Model: <span className="code-pill">{msg.model_name}</span>
                    </div>
                  )}

                  {msg.citation_warning && (
                    <div className="alert alert-warning" style={{ marginTop: 10, marginBottom: 0 }}>
                      <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                      <span>{msg.citation_warning}</span>
                    </div>
                  )}

                  {msg.citations && msg.citations.length > 0 && (
                    <details className="accordion" open>
                      <summary>
                        <span>Source Citations ({msg.citations.length})</span>
                        <ChevronDown size={15} />
                      </summary>
                      <div className="accordion-body">
                        {msg.citations.map((cit, cIdx) => (
                          <div key={`${cit.chunk_id}-${cIdx}`} className="citation-item">
                            <div>
                              <strong>
                                {cIdx + 1}. {cit.document_name}
                              </strong>{" "}
                              — Page <span className="code-pill">{cit.page_number}</span> · Company:{" "}
                              <span className="code-pill">{cit.company_name}</span> (
                              {cit.financial_year || "N/A"})
                              {typeof cit.similarity_score === "number" && (
                                <>
                                  {" "}
                                  · Relevance:{" "}
                                  <span className="code-pill">
                                    {cit.similarity_score.toFixed(3)}
                                  </span>
                                </>
                              )}
                            </div>
                            <blockquote className="citation-quote">{cit.excerpt}</blockquote>
                          </div>
                        ))}
                      </div>
                    </details>
                  )}

                  {msg.retrieved_contexts && msg.retrieved_contexts.length > 0 && (
                    <details className="accordion">
                      <summary>
                        <span>
                          Retrieved Context Inspection ({msg.retrieved_contexts.length} chunks)
                        </span>
                        <ChevronDown size={15} />
                      </summary>
                      <div className="accordion-body">
                        {msg.retrieved_contexts.map((ctx, rIdx) => (
                          <div key={`${ctx.chunk_id}-${rIdx}`} className="citation-item">
                            <div>
                              <strong>Chunk {rIdx + 1}</strong> ·{" "}
                              <span className="code-pill">{ctx.document_name}</span> · Page{" "}
                              <span className="code-pill">{ctx.page_number}</span>
                              {typeof ctx.similarity_score === "number" && (
                                <> · Score: {ctx.similarity_score.toFixed(4)}</>
                              )}
                            </div>
                            <pre className="chunk-pre">{ctx.content}</pre>
                          </div>
                        ))}
                      </div>
                    </details>
                  )}
                </>
              )}
            </div>
          </div>
        ))}

        {isSending && (
          <div className="chat-row assistant">
            <div className="chat-avatar assistant">AI</div>
            <div className="chat-body" style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <Loader2 size={16} className="spin" />
              <span style={{ color: "#5a6577", fontSize: "0.9rem" }}>
                Retrieving evidence and generating grounded response...
              </span>
            </div>
          </div>
        )}
      </div>

      <form className="chat-input-form" onSubmit={handleSend}>
        <input
          type="text"
          className="chat-input"
          placeholder="Ask a question across your uploaded financial reports..."
          value={input}
          onChange={(e) => setInput(e.target.value)}
          disabled={isSending}
        />
        <button
          type="submit"
          className="btn btn-primary"
          disabled={isSending || !input.trim()}
        >
          <Send size={15} />
          Ask
        </button>
      </form>
    </div>
  );
}
