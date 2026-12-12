from dataclasses import asdict
from pathlib import Path
import sys
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import streamlit as st

from maintidoc.agent import AgenticRAGPipeline
from maintidoc.config import load_settings
from maintidoc.ingestion import MAX_UPLOAD_BYTES, document_id_for, index_pdf

ASSETS_DIR = Path(__file__).with_name("assets")
WORDMARK_PATH = ASSETS_DIR / "maintidoc-wordmark.png"
EMBLEM_PATH = ASSETS_DIR / "maintidoc-emblem.png"

st.set_page_config(
    page_title="MaintiDoc",
    page_icon=Image.open(EMBLEM_PATH).copy(),
    layout="wide",
    initial_sidebar_state="expanded",
)

styles_path = Path(__file__).with_name("styles.css")
st.markdown(
    f"<style>{styles_path.read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_agent_pipeline() -> AgenticRAGPipeline:
    return AgenticRAGPipeline(settings=load_settings(PROJECT_ROOT))


def _initialize_session() -> None:
    st.session_state.setdefault("active_document", None)
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("last_upload_attempt", None)
    st.session_state.setdefault("last_upload_error", None)


def _render_sources(evidence: list[dict[str, Any]]) -> None:
    if not evidence:
        st.caption("No passages met the relevance threshold.")
        return

    unique_sources = []
    for item in evidence:
        citation = f"{item['source']}, p. {item['page']}"
        if citation not in unique_sources:
            unique_sources.append(citation)
    st.caption("Sources: " + " · ".join(unique_sources))

    with st.expander(f"View evidence ({len(evidence)} passages)"):
        for index, item in enumerate(evidence, start=1):
            st.markdown(
                f"**{item['source']} · page {item['page']}** "
                f"<span class='source-kind'>{item['content_type']}</span>",
                unsafe_allow_html=True,
            )
            st.write(item["content"])
            if index < len(evidence):
                st.divider()


def _render_message(message: dict[str, Any]) -> None:
    role = message["role"]
    if role == "error":
        st.error(message["content"])
        return

    with st.chat_message(role):
        speaker = "Your question" if role == "user" else "MaintiDoc"
        st.markdown(
            f"<div class='turn-label'>{speaker}</div>",
            unsafe_allow_html=True,
        )
        if role == "assistant" and message.get("abstained"):
            st.markdown(
                "<div class='evidence-note' role='status'>"
                "<strong>Evidence check</strong>"
                "<span>No passages met the relevance threshold.</span>"
                "</div>",
                unsafe_allow_html=True,
            )
        st.markdown(message["content"])
        if role == "assistant":
            tools_used = message.get("tools_used", [])
            if tools_used:
                tool_labels = {
                    "search_document_text": "Document text",
                    "search_document_figures": "CLIP figure search",
                }
                labels = [tool_labels.get(name, name) for name in tools_used]
                st.caption("Search used: " + " · ".join(labels))
            _render_sources(message.get("evidence", []))


_initialize_session()
settings = load_settings(PROJECT_ROOT)

with st.sidebar:
    st.image(str(WORDMARK_PATH), width=184)
    st.caption("Maintenance document assistant")
    st.divider()
    st.markdown("### Current document")
    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        max_upload_size=MAX_UPLOAD_BYTES // (1024 * 1024),
        help="Text, tables, figures, and image descriptions are indexed locally.",
        key="pdf_upload",
    )

    if uploaded_file is None:
        st.info("Upload a PDF to start asking questions.")

    active_document = st.session_state["active_document"]
    if active_document:
        st.markdown(f"**{active_document['filename']}**")
        st.caption(f"{active_document['page_count']} pages · indexed and ready")
        st.markdown(
            f"<div class='document-metrics'>"
            f"<span>{active_document['text_chunks']} text passages</span>"
            f"<span>{active_document['tables']} tables</span>"
            f"<span>{active_document['images']} images described</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    if uploaded_file is not None:
        pdf_bytes = uploaded_file.getvalue()
        upload_id = document_id_for(pdf_bytes)
        if (
            st.session_state["active_document"] is None
            or st.session_state["active_document"]["document_id"] != upload_id
        ) and st.session_state["last_upload_attempt"] != upload_id:
            st.session_state["last_upload_attempt"] = upload_id
            st.session_state["last_upload_error"] = None
            st.session_state["active_document"] = None
            st.session_state["messages"] = []
            progress_bar = st.progress(0.0)
            status = st.status("Preparing the PDF", expanded=True)

            def update_progress(label: str, fraction: float) -> None:
                status.update(label=label, state="running")
                progress_bar.progress(fraction)

            try:
                result = index_pdf(
                    pdf_bytes,
                    uploaded_file.name,
                    progress=update_progress,
                    settings=settings,
                )
                st.session_state["active_document"] = asdict(result)
                st.session_state["messages"] = []
                st.session_state["last_upload_error"] = None
                status.update(label="Document indexed and ready", state="complete")
                st.rerun()
            except Exception as error:
                status.update(label="Indexing failed", state="error")
                st.session_state["active_document"] = None
                st.session_state["last_upload_error"] = str(error)
                with st.expander("Technical details"):
                    st.exception(error)

        if st.session_state["last_upload_error"]:
            st.error(f"Could not index this PDF: {st.session_state['last_upload_error']}")
            if st.button("Retry indexing", use_container_width=True):
                st.session_state["last_upload_attempt"] = None
                st.session_state["last_upload_error"] = None
                st.rerun()

    st.divider()
    st.markdown("### Local models")
    st.caption(f"Agent: `{settings.agent_model}`")
    st.caption(f"RAG baseline: `{settings.llm_model}`")
    st.caption(f"Image descriptions: `{settings.vlm_model}`")
    st.caption("Embeddings: `nomic-embed-text` · CLIP ONNX")

brand_column, title_column, status_column = st.columns(
    [0.65, 5.5, 1.8],
    vertical_alignment="center",
)
with brand_column:
    st.image(str(EMBLEM_PATH), width=48)
with title_column:
    st.markdown(
        "<div class='workbench-title'>"
        "<h1>Ask about your document</h1>"
        "<p>Answers cite the pages that support them.</p>"
        "</div>",
        unsafe_allow_html=True,
    )
with status_column:
    st.markdown(
        "<div class='local-badge'><span></span> Local processing</div>",
        unsafe_allow_html=True,
    )
st.markdown("<div class='workbench-rule'></div>", unsafe_allow_html=True)

active_document = st.session_state["active_document"]
if active_document is None:
    st.markdown(
        "<div class='empty-state'>"
        "<div class='empty-rule'></div>"
        "<h2>Find the detail your document contains.</h2>"
        "<p>Upload a maintenance PDF in the left panel. MaintiDoc indexes its text, "
        "tables, and figure descriptions before you ask a question.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

for saved_message in st.session_state["messages"]:
    _render_message(saved_message)

question = st.chat_input(
    "Ask a question about this PDF",
    disabled=active_document is None,
    max_chars=2000,
)
if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    try:
        recent_history = [
            {"role": item["role"], "content": item["content"]}
            for item in st.session_state["messages"][:-1]
            if item["role"] in {"user", "assistant"}
        ][-8:]
        with st.spinner("Finding evidence in the active document..."):
            result = get_agent_pipeline().answer_question(
                question,
                document_id=active_document["document_id"],
                history=recent_history,
                page_count=active_document["page_count"],
            )
        answer = result["answer"].split("\n\nSources:", maxsplit=1)[0].strip()
        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": answer,
                "evidence": result["evidence"],
                "tools_used": result["tools_used"],
                "abstained": result["abstained"],
            }
        )
    except Exception as error:
        st.session_state["messages"].append(
            {
                "role": "error",
                "content": f"Could not answer this question: {error}",
            }
        )
    st.rerun()
