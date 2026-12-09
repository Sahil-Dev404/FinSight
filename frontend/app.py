"""Main Streamlit dashboard for FinSight Phase 1."""

import streamlit as st

from components.chat_interface import render_chat_interface
from components.document_upload import render_document_management
from components.sidebar import render_sidebar
from utils.api_client import APIClientError, FinSightAPIClient

st.set_page_config(
    page_title="FinSight — Financial Research Assistant",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    """Render the FinSight main dashboard, document manager, and research chat."""
    client = FinSightAPIClient()

    health: dict | None = None
    documents: list[dict] = []

    try:
        health = client.check_health()
        docs_payload = client.list_documents()
        documents = docs_payload.get("documents", [])
    except APIClientError as exc:
        st.error(exc.message)

    filters = render_sidebar(client=client, documents=documents, health=health)

    # Top Header & Overview Metrics (Section 7.1)
    st.title("FinSight Financial Research Assistant")
    st.markdown(
        "Analyze corporate annual reports, quarterly filings, and earnings transcripts "
        "with grounded answers and verifiable page citations."
    )

    uploaded_count = len(documents)
    processed_count = sum(1 for d in documents if d.get("status") == "processed")
    total_chunks = sum(int(d.get("total_chunks", 0)) for d in documents)
    companies_count = len(
        {str(d.get("company_name", "")).strip() for d in documents if d.get("company_name")}
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Uploaded Documents", uploaded_count)
    m2.metric("Processed Documents", processed_count)
    m3.metric("Indexed Vector Chunks", total_chunks)
    m4.metric("Companies Covered", companies_count)

    st.divider()

    tab_assistant, tab_documents = st.tabs(
        ["AI Research Assistant", "Document Management"]
    )

    with tab_assistant:
        render_chat_interface(client=client, filters=filters, documents=documents)

    with tab_documents:
        render_document_management(client=client, documents=documents)


if __name__ == "__main__":
    main()
