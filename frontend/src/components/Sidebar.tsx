import { AlertTriangle, CheckCircle2, Trash2, XCircle } from "lucide-react";
import type { DocumentInfo, HealthResponse, ResearchFilters } from "../types/api";

interface SidebarProps {
  health: HealthResponse | null;
  documents: DocumentInfo[];
  filters: ResearchFilters;
  onFiltersChange: (next: ResearchFilters) => void;
  onClearConversation: () => void;
}

export function Sidebar({
  health,
  documents,
  filters,
  onFiltersChange,
  onClearConversation,
}: SidebarProps) {
  const companies = Array.from(
    new Set(documents.map((d) => d.company_name.trim()).filter(Boolean))
  ).sort();

  const years = Array.from(
    new Set(documents.map((d) => d.financial_year.trim()).filter(Boolean))
  ).sort((a, b) => b.localeCompare(a));

  const docTypes = Array.from(
    new Set(documents.map((d) => d.document_type.trim()).filter(Boolean))
  ).sort();

  return (
    <aside className="sidebar">
      <div className="sidebar-brand">
        <h1>FinSight</h1>
        <p className="sidebar-subtitle">AI-Powered Investor Intelligence Platform · Phase 1</p>
      </div>

      <hr className="sidebar-divider" />

      <div>
        <h3 className="sidebar-section-title">System Status</h3>
        {health ? (
          <>
            <div className="alert alert-success">
              <CheckCircle2 size={16} style={{ flexShrink: 0, marginTop: 2 }} />
              <span>Backend Connected</span>
            </div>
            {!health.gemini_configured && (
              <div className="alert alert-warning">
                <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                <span>
                  <code>GEMINI_API_KEY</code> is not set in <code>.env</code>. Upload &amp;
                  indexing work; add your key to run Gemini Q&amp;A.
                </span>
              </div>
            )}
          </>
        ) : (
          <div className="alert alert-error">
            <XCircle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
            <span>Backend Disconnected</span>
          </div>
        )}
      </div>

      <hr className="sidebar-divider" />

      <div>
        <h3 className="sidebar-section-title">Company Research Filters</h3>
        <p className="sidebar-caption">
          Filter Q&amp;A retrieval dynamically using indexed document metadata.
        </p>

        <div className="field-group">
          <label className="field-label" htmlFor="filter-company">
            Company
          </label>
          <select
            id="filter-company"
            className="select-input"
            value={filters.company_name ?? ""}
            onChange={(e) =>
              onFiltersChange({
                ...filters,
                company_name: e.target.value || null,
              })
            }
          >
            <option value="">All Companies</option>
            {companies.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </div>

        <div className="field-group">
          <label className="field-label" htmlFor="filter-year">
            Financial Year
          </label>
          <select
            id="filter-year"
            className="select-input"
            value={filters.financial_year ?? ""}
            onChange={(e) =>
              onFiltersChange({
                ...filters,
                financial_year: e.target.value || null,
              })
            }
          >
            <option value="">All Years</option>
            {years.map((y) => (
              <option key={y} value={y}>
                {y}
              </option>
            ))}
          </select>
        </div>

        <div className="field-group">
          <label className="field-label" htmlFor="filter-type">
            Document Type
          </label>
          <select
            id="filter-type"
            className="select-input"
            value={filters.document_type ?? ""}
            onChange={(e) =>
              onFiltersChange({
                ...filters,
                document_type: e.target.value || null,
              })
            }
          >
            <option value="">All Types</option>
            {docTypes.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
        </div>

        <div className="field-group">
          <label className="field-label" htmlFor="filter-topk">
            <span>Retrieved Chunks (Top-K)</span>
            <span className="code-pill">{filters.top_k}</span>
          </label>
          <input
            id="filter-topk"
            type="range"
            className="range-input"
            min={1}
            max={15}
            value={filters.top_k}
            onChange={(e) =>
              onFiltersChange({
                ...filters,
                top_k: Number(e.target.value),
              })
            }
          />
          <div className="range-scale">
            <span>1</span>
            <span>15</span>
          </div>
        </div>
      </div>

      <hr className="sidebar-divider" />

      <button type="button" className="btn btn-full" onClick={onClearConversation}>
        <Trash2 size={15} />
        Clear Conversation
      </button>
    </aside>
  );
}
