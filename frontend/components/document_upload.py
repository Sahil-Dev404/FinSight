"""Document upload and management component for FinSight."""

from typing import Any

import streamlit as st

from utils.api_client import APIClientError, FinSightAPIClient

_DOCUMENT_TYPE_OPTIONS = [
    ("Auto-detect from filename", ""),
    ("Annual Report (10-K)", "annual_report"),
    ("Quarterly Report (10-Q)", "quarterly_report"),
    ("Earnings Call Transcript", "earnings_transcript"),
    ("General Financial Document", "financial_document"),
]


def render_document_management(
    client: FinSightAPIClient,
    documents: list[dict[str, Any]],
) -> None:
    """Render the PDF upload form and uploaded document inventory with deletion."""
    st.subheader("Upload Financial Document")
    st.caption(
        "Upload company annual reports, quarterly statements, or earnings call transcripts (PDF)."
    )

    with st.form("upload_document_form", clear_on_submit=True):
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type=["pdf"],
            accept_multiple_files=False,
        )
        col1, col2 = st.columns(2)
        with col1:
            document_name = st.text_input(
                "Document Name (optional)",
                placeholder="e.g., Apple FY2026 Annual Report",
            )
            company_name = st.text_input(
                "Company Name (optional)",
                placeholder="e.g., Apple",
            )
        with col2:
            financial_year = st.text_input(
                "Financial Year (optional)",
                placeholder="e.g., 2026",
            )
            selected_label = st.selectbox(
                "Document Type",
                options=[label for label, _ in _DOCUMENT_TYPE_OPTIONS],
                index=0,
            )

        submitted = st.form_submit_button("Upload & Index Document", type="primary")

    if submitted:
        if uploaded_file is None:
            st.warning("Please select a PDF file before uploading.")
        else:
            doc_type_map = dict(_DOCUMENT_TYPE_OPTIONS)
            selected_type = doc_type_map.get(selected_label, "")
            with st.spinner(f"Extracting, chunking, and indexing '{uploaded_file.name}'..."):
                try:
                    result = client.upload_document(
                        filename=uploaded_file.name,
                        file_bytes=uploaded_file.getvalue(),
                        document_name=document_name,
                        company_name=company_name,
                        financial_year=financial_year,
                        document_type=selected_type or None,
                    )
                    doc_info = result.get("document", {})
                    st.success(
                        f"Indexed **{doc_info.get('document_name', uploaded_file.name)}** "
                        f"({doc_info.get('total_pages', 0)} pages, "
                        f"{doc_info.get('total_chunks', 0)} chunks)."
                    )
                    st.rerun()
                except APIClientError as exc:
                    st.error(exc.message)

    st.divider()
    st.subheader(f"Uploaded Documents ({len(documents)})")

    if not documents:
        st.info("No documents uploaded yet. Upload a financial PDF above to begin.")
        return

    for doc in documents:
        doc_id = str(doc.get("document_id", ""))
        size_kb = float(doc.get("file_size_bytes", 0)) / 1024.0
        size_label = f"{size_kb / 1024.0:.2f} MB" if size_kb >= 1024.0 else f"{size_kb:.1f} KB"

        with st.container(border=True):
            info_col, action_col = st.columns([5, 1])
            with info_col:
                st.markdown(f"**{doc.get('document_name', doc.get('source_filename', 'Document'))}**")
                st.caption(
                    f"Company: `{doc.get('company_name', 'Unknown')}` · "
                    f"Year: `{doc.get('financial_year') or 'N/A'}` · "
                    f"Type: `{doc.get('document_type', 'financial_document')}` · "
                    f"Status: `{doc.get('status', 'unknown')}`"
                )
                st.caption(
                    f"File: `{doc.get('source_filename', '')}` ({size_label}) · "
                    f"Pages: `{doc.get('total_pages', 0)}` · "
                    f"Chunks: `{doc.get('total_chunks', 0)}` · "
                    f"ID: `{doc_id}`"
                )
            with action_col:
                if st.button("Delete", key=f"delete_{doc_id}", use_container_width=True):
                    with st.spinner("Removing document and vector embeddings..."):
                        try:
                            del_res = client.delete_document(doc_id)
                            st.success(
                                f"Deleted `{doc_id}` ({del_res.get('deleted_vectors', 0)} vectors removed)."
                            )
                            st.rerun()
                        except APIClientError as exc:
                            st.error(exc.message)
