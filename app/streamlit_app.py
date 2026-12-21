from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import streamlit as st

from maintidoc.agent import AgenticRAGPipeline
from maintidoc.config import load_settings
from maintidoc.ingestion import (
    MAX_UPLOAD_BYTES,
    PHOTO_MAX_UPLOAD_BYTES,
    document_id_for,
    index_pdf,
    photo_id_for,
)
from maintidoc.rag import evidence_citation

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
    st.session_state.setdefault("active_photo", None)
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("last_upload_attempt", None)
    st.session_state.setdefault("last_upload_error", None)


def _render_sources(evidence: list[dict[str, Any]]) -> None:
    if not evidence:
        st.caption("No supporting evidence was found.")
        return

    unique_sources = []
    for item in evidence:
        citation = evidence_citation(item).strip("[]")
        if citation not in unique_sources:
            unique_sources.append(citation)
    st.caption("Sources: " + " · ".join(unique_sources))

    with st.expander(f"View evidence ({len(evidence)} passages)"):
        for index, item in enumerate(evidence, start=1):
            location = (
                f"page {item['page']}"
                + (
                    f" · {item['reference']}"
                    if item.get("reference")
                    else ""
                )
                if item.get("page") is not None
                else str(item.get("reference") or "case evidence")
            )
            st.markdown(
                f"**{item['source']} · {location}** "
                f"<span class='source-kind'>{item['content_type']}</span>",
                unsafe_allow_html=True,
            )
            if item.get("content_type") == "table":
                st.markdown(item["content"])
            else:
                st.write(item["content"])
            if index < len(evidence):
                st.divider()


def _render_message(message: dict[str, Any], message_index: int) -> None:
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
                "<span>No supporting evidence was found for this question.</span>"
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
                    "inspect_user_photo": "Technician photo",
                    "search_similar_photo": "Similar manual figures",
                    "get_equipment_history": "Intervention history",
                }
                labels = [tool_labels.get(name, name) for name in tools_used]
                st.caption("Evidence route: " + " · ".join(labels))
            _render_sources(message.get("evidence", []))
            for warning in message.get("warnings", []):
                st.warning(warning)
            ticket_draft = message.get("ticket_draft")
            if ticket_draft:
                st.markdown("**Maintenance ticket draft**")
                st.json(ticket_draft)
                if message.get("ticket_result"):
                    st.success(
                        f"Ticket {message['ticket_result']['ticket_id']} created after human approval."
                    )
                else:
                    draft_key = hashlib.sha256(
                        json.dumps(ticket_draft, sort_keys=True, ensure_ascii=False).encode(
                            "utf-8"
                        )
                    ).hexdigest()[:12]
                    approved = st.checkbox(
                        "I approve creating this maintenance ticket.",
                        key=f"ticket-approval-{message_index}-{draft_key}",
                    )
                    approver = st.text_input(
                        "Approver name or ID",
                        key=f"ticket-approver-{message_index}-{draft_key}",
                        help="Enter the human reviewer who approved this draft.",
                    ).strip()
                    if st.button(
                        "Create ticket",
                        key=f"ticket-create-{message_index}-{draft_key}",
                        disabled=not approved or not approver,
                    ):
                        with st.spinner("Creating the approved ticket..."):
                            message["ticket_result"] = get_agent_pipeline().create_ticket(
                                ticket_draft,
                                approved_by=approver,
                            )
                        st.rerun()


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

    photo_file = st.file_uploader(
        "Upload a technician photo",
        type=["png", "jpg", "jpeg", "webp"],
        max_upload_size=PHOTO_MAX_UPLOAD_BYTES // (1024 * 1024),
        help="The photo is inspected for the current case and is not added to the PDF collections.",
        key="photo_upload",
    )
    camera_file = st.camera_input("Or take a technician photo", key="camera_photo")
    selected_photo = camera_file or photo_file
    if selected_photo is not None:
        photo_bytes = selected_photo.getvalue()
        photo_id = photo_id_for(photo_bytes)
        if st.session_state["active_photo"] is None or st.session_state["active_photo"]["photo_id"] != photo_id:
            st.session_state["active_photo"] = {
                "photo_id": photo_id,
                "filename": Path(selected_photo.name or "technician-photo").name,
                "bytes": photo_bytes,
            }

    active_photo = st.session_state["active_photo"]
    if active_photo:
        st.markdown(f"**Photo:** {active_photo['filename']}")
        st.image(active_photo["bytes"], caption="Current technician photo", use_container_width=True)

    st.session_state["equipment_id"] = st.text_input(
        "Equipment ID (optional)",
        value=st.session_state.get("equipment_id", ""),
        help="Used to query intervention history and attach the ticket to equipment.",
        key="equipment_id_input",
    )

    if uploaded_file is None:
        st.info("Upload a PDF, a technician photo, or both to start asking questions.")

    active_document = st.session_state["active_document"]
    if active_document:
        st.markdown(f"**{active_document['filename']}**")
        st.caption(f"{active_document['page_count']} pages · indexed and ready")
        st.markdown(
            f"<div class='document-metrics'>"
            f"<span>{active_document.get('searchable_passages', active_document['text_chunks'])} searchable passages</span>"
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
        "<p>Answers cite the evidence that supports them.</p>"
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
        "<p>Upload a maintenance PDF, a technician photo, or both. MaintiDoc keeps "
        "the evidence route visible before you ask a question.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

for message_index, saved_message in enumerate(st.session_state["messages"]):
    _render_message(saved_message, message_index)

question = st.chat_input(
    "Ask about the PDF or technician photo",
    disabled=active_document is None and active_photo is None,
    max_chars=2000,
)
if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    try:
        recent_history = [
            {
                "role": item["role"],
                "content": item["content"],
                "evidence": item.get("evidence", []),
            }
            for item in st.session_state["messages"][:-1]
            if item["role"] in {"user", "assistant"}
        ][-8:]
        with st.spinner("Finding evidence in the active document..."):
            result = get_agent_pipeline().answer_question(
                question,
                document_id=(active_document["document_id"] if active_document else None),
                history=recent_history,
                page_count=(active_document["page_count"] if active_document else None),
                photo_bytes=(active_photo["bytes"] if active_photo else None),
                photo_filename=(active_photo["filename"] if active_photo else "technician-photo"),
                equipment_id=st.session_state.get("equipment_id", "").strip() or None,
            )
        answer = result["answer"].split("\n\nSources:", maxsplit=1)[0].strip()
        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": answer,
                "evidence": result["evidence"],
                "tools_used": result["tools_used"],
                "abstained": result["abstained"],
                "ticket_draft": result.get("ticket_draft"),
                "warnings": result.get("warnings", []),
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
