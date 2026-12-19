import type {
  ChatRequestPayload,
  ChatResponse,
  DocumentDeleteResponse,
  DocumentListResponse,
  DocumentUploadResponse,
  HealthResponse,
} from "../types/api";

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000"
).replace(/\/+$/, "");

export class APIClientError extends Error {
  statusCode?: number;

  constructor(message: string, statusCode?: number) {
    super(message);
    this.name = "APIClientError";
    this.statusCode = statusCode;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init);
  } catch {
    throw new APIClientError(
      `Cannot connect to FinSight backend at ${API_BASE_URL}. Ensure the FastAPI server is running.`
    );
  }

  if (!response.ok) {
    let message = `Backend returned HTTP ${response.status}.`;
    try {
      const payload = (await response.json()) as Record<string, unknown>;
      if (typeof payload.message === "string") {
        message = payload.message;
      } else if (typeof payload.detail === "string") {
        message = payload.detail;
      }
    } catch {
      // Ignore invalid JSON error bodies and fall back to status text.
    }
    throw new APIClientError(message, response.status);
  }

  return (await response.json()) as T;
}

export const apiClient = {
  checkHealth(): Promise<HealthResponse> {
    return requestJson<HealthResponse>("/health");
  },

  listDocuments(): Promise<DocumentListResponse> {
    return requestJson<DocumentListResponse>("/documents");
  },

  uploadDocument(params: {
    file: File;
    documentName?: string;
    companyName?: string;
    financialYear?: string;
    documentType?: string;
  }): Promise<DocumentUploadResponse> {
    const formData = new FormData();
    formData.append("file", params.file);
    if (params.documentName?.trim()) {
      formData.append("document_name", params.documentName.trim());
    }
    if (params.companyName?.trim()) {
      formData.append("company_name", params.companyName.trim());
    }
    if (params.financialYear?.trim()) {
      formData.append("financial_year", params.financialYear.trim());
    }
    if (params.documentType?.trim()) {
      formData.append("document_type", params.documentType.trim());
    }

    return requestJson<DocumentUploadResponse>("/documents/upload", {
      method: "POST",
      body: formData,
    });
  },

  deleteDocument(documentId: string): Promise<DocumentDeleteResponse> {
    return requestJson<DocumentDeleteResponse>(`/documents/${encodeURIComponent(documentId)}`, {
      method: "DELETE",
    });
  },

  sendChatMessage(payload: ChatRequestPayload): Promise<ChatResponse> {
    return requestJson<ChatResponse>("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  clearChatHistory(sessionId: string): Promise<{ message: string; deleted_messages: number }> {
    return requestJson<{ message: string; deleted_messages: number }>(
      `/chat/history?session_id=${encodeURIComponent(sessionId)}`,
      { method: "DELETE" }
    );
  },
};
