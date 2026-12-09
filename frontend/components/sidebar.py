"""Sidebar component for FinSight navigation, status, and metadata filters."""

from typing import Any

import streamlit as st

from utils.api_client import APIClientError, FinSightAPIClient


def render_sidebar(
    client: FinSightAPIClient,
    documents: list[dict[str, Any]],
    health: dict[str, Any] | None,
) -> dict[str, Any]:
    """Render branding, backend status, dynamic research filters, and chat controls."""
    with st.sidebar:
        st.title("FinSight")
        st.caption("AI-Powered Investor Intelligence Platform · Phase 1")
        st.divider()

        st.subheader("System Status")
        if health is not None:
            st.success("Backend Connected")
            if not health.get("gemini_configured", False):
                st.warning(
                    "GEMINI_API_KEY is not set in `.env`. Upload & indexing work; "
                    "add your key to `.env` to run Gemini Q&A."
                )
        else:
            st.error("Backend Disconnected")

        st.divider()
        st.subheader("Company Research Filters")
        st.caption("Filter Q&A retrieval dynamically using indexed document metadata.")

        companies = sorted(
            {
                str(doc.get("company_name", "")).strip()
                for doc in documents
                if doc.get("company_name")
            }
        )
        years = sorted(
            {
                str(doc.get("financial_year", "")).strip()
                for doc in documents
                if doc.get("financial_year")
            },
            reverse=True,
        )
        doc_types = sorted(
            {
                str(doc.get("document_type", "")).strip()
                for doc in documents
                if doc.get("document_type")
            }
        )

        selected_company = st.selectbox(
            "Company",
            options=["All Companies", *companies],
            index=0,
        )
        selected_year = st.selectbox(
            "Financial Year",
            options=["All Years", *years],
            index=0,
        )
        selected_type = st.selectbox(
            "Document Type",
            options=["All Types", *doc_types],
            index=0,
        )
        top_k = st.slider(
            "Retrieved Chunks (Top-K)",
            min_value=1,
            max_value=15,
            value=5,
            help="Number of document passages retrieved per question.",
        )

        st.divider()
        if st.button("Clear Conversation", use_container_width=True):
            session_id = st.session_state.get("session_id")
            if session_id:
                try:
                    client.clear_chat_history(session_id=session_id)
                except APIClientError:
                    pass
            st.session_state["messages"] = []
            st.session_state["session_id"] = None
            st.rerun()

    return {
        "company_name": None if selected_company == "All Companies" else selected_company,
        "financial_year": None if selected_year == "All Years" else selected_year,
        "document_type": None if selected_type == "All Types" else selected_type,
        "top_k": top_k,
    }
