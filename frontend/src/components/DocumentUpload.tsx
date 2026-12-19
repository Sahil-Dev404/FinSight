import { useRef, useState, type FormEvent } from "react";
import { AlertCircle, CheckCircle2, FileText, Loader2, Trash2, Upload } from "lucide-react";
import { APIClientError, apiClient } from "../services/apiClient";
import type { DocumentInfo } from "../types/api";

interface DocumentUploadProps {
  documents: DocumentInfo[];
  onRefresh: () => Promise<void>;
}

const DOCUMENT_TYPE_OPTIONS = [
  { label: "Auto-detect from filename", value: "" },
  { label: "Annual Report (10-K)", value: "annual_report" },
  { label: "Quarterly Report (10-Q)", value: "quarterly_report" },
  { label: "Earnings Call Transcript", value: "earnings_transcript" },
  { label: "General Financial Document", value: "financial_document" },
];

function formatFileSize(bytes: number): string {
  const kb = bytes / 1024;
  return kb >= 1024 ? `${(kb / 1024).toFixed(2)} MB` : `${kb.toFixed(1)} KB`;
}

export function DocumentUpload({ documents, onRefresh }: DocumentUploadProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [documentName, setDocumentName] = useState("");
  const [companyName, setCompanyName] = useState("");
  const [financialYear, setFinancialYear] = useState("");
  const [documentType, setDocumentType] = useState("");

  const [isUploading, setIsUploading] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<{
    type: "success" | "error" | "warning";
    text: string;
  } | null>(null);

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (!selectedFile) {
      setFeedback({ type: "warning", text: "Please select a PDF file before uploading." });
      return;
    }

    setIsUploading(true);
    setFeedback(null);
    try {
      const result = await apiClient.uploadDocument({
        file: selectedFile,
        documentName,
        companyName,
        financialYear,
        documentType,
      });
      const doc = result.document;
      setFeedback({
        type: "success",
        text: `Indexed ${doc.document_name} (${doc.total_pages} pages, ${doc.total_chunks} chunks).`,
      });
      setSelectedFile(null);
      setDocumentName("");
      setCompanyName("");
      setFinancialYear("");
      setDocumentType("");
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
      await onRefresh();
    } catch (err) {
      const msg =
        err instanceof APIClientError ? err.message : "Failed to upload and index PDF.";
      setFeedback({ type: "error", text: msg });
    } finally {
      setIsUploading(false);
    }
  }

  async function handleDelete(documentId: string) {
    setDeletingId(documentId);
    setFeedback(null);
    try {
      const res = await apiClient.deleteDocument(documentId);
      setFeedback({
        type: "success",
        text: `Deleted ${documentId} (${res.deleted_vectors} vectors removed).`,
      });
      await onRefresh();
    } catch (err) {
      const msg = err instanceof APIClientError ? err.message : "Failed to delete document.";
      setFeedback({ type: "error", text: msg });
    } finally {
      setDeletingId(null);
    }
  }

  return (
    <div>
      <h3 className="section-title">Upload Financial Document</h3>
      <p className="section-caption">
        Upload company annual reports, quarterly statements, or earnings call transcripts (PDF).
      </p>

      {feedback && (
        <div className={`alert alert-${feedback.type}`}>
          {feedback.type === "success" ? (
            <CheckCircle2 size={16} style={{ flexShrink: 0, marginTop: 2 }} />
          ) : (
            <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
          )}
          <span>{feedback.text}</span>
        </div>
      )}

      <form className="card" onSubmit={handleSubmit}>
        <div className="file-drop">
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <Upload size={18} color="#1f4e79" />
            <div>
              <div style={{ fontSize: "0.9rem", fontWeight: 500 }}>
                {selectedFile ? selectedFile.name : "Choose a PDF file"}
              </div>
              <div style={{ fontSize: "0.78rem", color: "#5a6577" }}>
                {selectedFile
                  ? formatFileSize(selectedFile.size)
                  : "PDF reports up to configured upload size limit"}
              </div>
            </div>
          </div>
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,application/pdf"
            onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
          />
        </div>

        <div className="form-grid">
          <div className="field-group">
            <label className="field-label" htmlFor="doc-name">
              Document Name (optional)
            </label>
            <input
              id="doc-name"
              type="text"
              className="text-input"
              placeholder="e.g., Apple FY2026 Annual Report"
              value={documentName}
              onChange={(e) => setDocumentName(e.target.value)}
            />
          </div>

          <div className="field-group">
            <label className="field-label" htmlFor="financial-year">
              Financial Year (optional)
            </label>
            <input
              id="financial-year"
              type="text"
              className="text-input"
              placeholder="e.g., 2026"
              value={financialYear}
              onChange={(e) => setFinancialYear(e.target.value)}
            />
          </div>

          <div className="field-group">
            <label className="field-label" htmlFor="company-name">
              Company Name (optional)
            </label>
            <input
              id="company-name"
              type="text"
              className="text-input"
              placeholder="e.g., Apple"
              value={companyName}
              onChange={(e) => setCompanyName(e.target.value)}
            />
          </div>

          <div className="field-group">
            <label className="field-label" htmlFor="doc-type">
              Document Type
            </label>
            <select
              id="doc-type"
              className="select-input"
              value={documentType}
              onChange={(e) => setDocumentType(e.target.value)}
            >
              {DOCUMENT_TYPE_OPTIONS.map((opt) => (
                <option key={opt.label} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div style={{ marginTop: 8 }}>
          <button type="submit" className="btn btn-primary" disabled={isUploading}>
            {isUploading ? (
              <>
                <Loader2 size={15} className="spin" />
                Extracting, chunking, and indexing...
              </>
            ) : (
              "Upload & Index Document"
            )}
          </button>
        </div>
      </form>

      <hr className="sidebar-divider" style={{ margin: "22px 0" }} />

      <h3 className="section-title">Uploaded Documents ({documents.length})</h3>

      {documents.length === 0 ? (
        <div className="alert alert-info">
          <FileText size={16} style={{ flexShrink: 0, marginTop: 2 }} />
          <span>No documents uploaded yet. Upload a financial PDF above to begin.</span>
        </div>
      ) : (
        documents.map((doc) => (
          <div key={doc.document_id} className="doc-card">
            <div>
              <div className="doc-title">{doc.document_name || doc.source_filename}</div>
              <div className="doc-meta">
                Company: <span className="code-pill">{doc.company_name || "Unknown"}</span> · Year:{" "}
                <span className="code-pill">{doc.financial_year || "N/A"}</span> · Type:{" "}
                <span className="code-pill">{doc.document_type}</span> · Status:{" "}
                <span className="code-pill">{doc.status}</span>
              </div>
              <div className="doc-meta" style={{ marginTop: 4 }}>
                File: <span className="code-pill">{doc.source_filename}</span> (
                {formatFileSize(doc.file_size_bytes)}) · Pages:{" "}
                <span className="code-pill">{doc.total_pages}</span> · Chunks:{" "}
                <span className="code-pill">{doc.total_chunks}</span> · ID:{" "}
                <span className="code-pill">{doc.document_id}</span>
              </div>
            </div>

            <button
              type="button"
              className="btn btn-danger-outline"
              disabled={deletingId === doc.document_id}
              onClick={() => handleDelete(doc.document_id)}
            >
              {deletingId === doc.document_id ? (
                <Loader2 size={15} className="spin" />
              ) : (
                <Trash2 size={15} />
              )}
              Delete
            </button>
          </div>
        ))
      )}
    </div>
  );
}
