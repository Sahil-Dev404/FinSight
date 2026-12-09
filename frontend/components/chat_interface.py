"""Conversational AI Research Assistant chat interface with citations and context inspection."""

from typing import Any

import streamlit as st

from utils.api_client import APIClientError, FinSightAPIClient


def _render_citations_and_context(message: dict[str, Any]) -> None:
    """Render verifiable source citations and expandable retrieved chunk inspection."""
    warning = message.get("citation_warning")
    if warning:
        st.warning(warning)

    citations = message.get("citations") or []
    if citations:
        with st.expander(f"Source Citations ({len(citations)})", expanded=True):
            for idx, cit in enumerate(citations, start=1):
                score = cit.get("similarity_score")
                score_str = f" · Relevance: `{score:.3f}`" if isinstance(score, (int, float)) else ""
                st.markdown(
                    f"**{idx}. {cit.get('document_name', 'Unknown')}** — "
                    f"Page `{cit.get('page_number', '?')}` · "
                    f"Company: `{cit.get('company_name', 'Unknown')}` "
                    f"({cit.get('financial_year') or 'N/A'}){score_str}"
                )
                st.caption(f"> {cit.get('excerpt', '')}")

    contexts = message.get("retrieved_contexts") or []
    if contexts:
        with st.expander(f"Retrieved Context Inspection ({len(contexts)} chunks)", expanded=False):
            for idx, ctx in enumerate(contexts, start=1):
                score = ctx.get("similarity_score")
                score_label = f" | Score: {score:.4f}" if isinstance(score, (int, float)) else ""
                st.markdown(
                    f"**Chunk {idx}** · `{ctx.get('document_name', 'Unknown')}` · "
                    f"Page `{ctx.get('page_number', '?')}`{score_label}"
                )
                st.text(ctx.get("content", ""))


def render_chat_interface(
    client: FinSightAPIClient,
    filters: dict[str, Any],
    documents: list[dict[str, Any]],
) -> None:
    """Render the conversational RAG chat UI and handle follow-up queries."""
    st.subheader("AI Financial Research Assistant")

    active_filters = [
        f"{k.replace('_', ' ').title()}: {v}"
        for k, v in filters.items()
        if k != "top_k" and v is not None
    ]
    if active_filters:
        st.info("Active Filters — " + " | ".join(active_filters))

    if not documents:
        st.info("Upload at least one financial PDF in **Document Management** before asking questions.")

    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = None

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_citations_and_context(msg)

    prompt = st.chat_input("Ask a question across your uploaded financial reports...")
    if not prompt:
        return

    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    history_payload = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state["messages"][:-1]
    ]

    with st.chat_message("assistant"):
        with st.spinner("Retrieving evidence and generating grounded response..."):
            try:
                response = client.send_chat_message(
                    question=prompt,
                    session_id=st.session_state.get("session_id"),
                    chat_history=history_payload,
                    top_k=filters.get("top_k"),
                    company_name=filters.get("company_name"),
                    financial_year=filters.get("financial_year"),
                    document_type=filters.get("document_type"),
                )
            except APIClientError as exc:
                st.error(exc.message)
                return

        st.session_state["session_id"] = response.get("session_id")
        answer = response.get("answer", "")
        st.markdown(answer)

        latency_r = response.get("retrieval_latency_ms", 0.0)
        latency_t = response.get("total_latency_ms", 0.0)
        st.caption(
            f"Retrieval: `{latency_r:.1f} ms` · Total: `{latency_t:.1f} ms` · "
            f"Model: `{response.get('model_name', '')}`"
        )

        assistant_msg = {
            "role": "assistant",
            "content": answer,
            "citations": response.get("citations", []),
            "retrieved_contexts": response.get("retrieved_contexts", []),
            "citation_warning": response.get("citation_warning"),
        }
        _render_citations_and_context(assistant_msg)
        st.session_state["messages"].append(assistant_msg)
