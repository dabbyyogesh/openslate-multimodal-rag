"""OpenSlate — Multimodal RAG Streamlit Application.

Dark-mode single-app Python UI powered by Google Gemini, ChromaDB, and SQLite,
with interchangeable Hybrid pdfplumber + Gemini Vision (cloud) and Unstructured.io
hi_res (local) document ingestion pipelines.
"""

from __future__ import annotations

import base64
import html
import inspect
import os
import re
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import streamlit as st
from streamlit_cookies_controller import CookieController, RemoveEmptyElementContainer

import db
import pipeline
from config import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    MAX_UPLOAD_MB,
    default_pdf_parser_mode,
    get_project_upload_dir,
    mask_api_key,
)
from styles import OPENSLATE_CSS

st.set_page_config(
    page_title="OpenSlate — Multimodal RAG",
    page_icon="🗂️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize database & inject custom dark theme
db.init_db()
st.markdown(OPENSLATE_CSS, unsafe_allow_html=True)
RemoveEmptyElementContainer()

# Browser cookie names (uniquely prefixed to avoid collisions on shared domains)
COOKIE_CTRL_KEY = "openslate_cookie_ctrl"
COOKIE_API_KEY = "openslate_mmrag_api_key"
COOKIE_OWNER_ID = "openslate_mmrag_owner_id"
API_KEY_COOKIE_DAYS = 30
OWNER_ID_COOKIE_DAYS = 90


# -------------------- Dialog Compatibility Helper --------------------

def _make_dialog(title: str, large: bool = False, on_dismiss=None):
    if hasattr(st, "dialog"):
        sig = inspect.signature(st.dialog)
        kwargs: dict[str, Any] = {}
        if large and "width" in sig.parameters:
            kwargs["width"] = "large"
        if on_dismiss is not None and "on_dismiss" in sig.parameters:
            kwargs["on_dismiss"] = on_dismiss
        return st.dialog(title, **kwargs)
    return None


def _dismiss_create_project() -> None:
    st.session_state.trigger_create_project = False


def _dismiss_pipeline_modal() -> None:
    st.session_state.trigger_pipeline_modal = False
    st.session_state.auto_run_doc_id = None


def _dismiss_delete_project_modal() -> None:
    st.session_state.trigger_delete_project_id = None


def request_delete_project(project_id: str) -> None:
    st.session_state.trigger_create_project = False
    st.session_state.trigger_pipeline_modal = False
    st.session_state.trigger_delete_project_id = project_id


# -------------------- Session State Helpers --------------------

def _init_state() -> None:
    defaults = {
        "view": "projects",
        "project_id": None,
        "chat_id": None,
        "project_view_mode": "grid",
        "pipeline_doc_id": None,
        "pipeline_tab": "Save File",
        "selected_chunk_id": None,
        "chunk_filter": "All",
        "trigger_create_project": False,
        "trigger_pipeline_modal": False,
        "trigger_delete_project_id": None,
        "auto_run_doc_id": None,
        "user_google_api_key": "",
        "api_key_feedback": None,
        "owner_id": str(uuid.uuid4()),
        "_pending_cookie_ops": [],
        "_cookie_hydrated_owner": False,
        "_cookie_hydrated_key": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _queue_cookie_set(name: str, value: str, days: int) -> None:
    st.session_state["_pending_cookie_ops"].append(("set", name, value, days))


def _queue_cookie_remove(name: str) -> None:
    st.session_state["_pending_cookie_ops"].append(("remove", name, "", 0))


def _sync_browser_cookies() -> None:
    """Restore API key & owner_id from browser cookies and flush pending updates.

    Queued set/remove operations run at the start of a normal render pass (not
    immediately before st.rerun()) so the component iframe always commits them
    in the browser.
    """
    ctrl = CookieController(key=COOKIE_CTRL_KEY)
    cookies = ctrl.getAll() or {}

    # Hydrate persistent workspace owner_id once browser cookies arrive
    cookie_owner = str(cookies.get(COOKIE_OWNER_ID) or "").strip()
    if cookie_owner and not st.session_state["_cookie_hydrated_owner"]:
        st.session_state["owner_id"] = cookie_owner
        st.session_state["_cookie_hydrated_owner"] = True

    # Hydrate saved Gemini API key once browser cookies arrive
    cookie_key = str(cookies.get(COOKIE_API_KEY) or "").strip()
    if cookie_key and not st.session_state["_cookie_hydrated_key"]:
        if not st.session_state.get("user_google_api_key"):
            st.session_state["user_google_api_key"] = cookie_key
        st.session_state["_cookie_hydrated_key"] = True

    # Flush queued cookie mutations without an immediate st.rerun()
    pending = st.session_state.get("_pending_cookie_ops") or []
    if pending:
        st.session_state["_pending_cookie_ops"] = []
        for op, name, value, days in pending:
            if op == "set":
                ctrl.set(
                    name,
                    value,
                    path="/",
                    expires=datetime.now() + timedelta(days=days),
                    max_age=days * 86400,
                    same_site="lax",
                )
            elif op == "remove" and name in (ctrl.getAll() or {}):
                ctrl.remove(name, path="/", same_site="lax")


def _active_api_key() -> str:
    return (st.session_state.get("user_google_api_key") or "").strip()


def _has_api_key() -> bool:
    return bool(_active_api_key())


def _active_owner_id() -> str:
    return st.session_state["owner_id"]


def _save_and_verify_api_key(raw_key: str) -> None:
    cleaned = (raw_key or "").strip()
    if not cleaned:
        st.session_state.api_key_feedback = ("error", "Please paste your Gemini API key first.")
        return
    with st.spinner("Verifying your Gemini API key..."):
        ok, msg = pipeline.validate_gemini_api_key(cleaned)
    if ok:
        st.session_state.user_google_api_key = cleaned
        st.session_state["_cookie_hydrated_key"] = True
        st.session_state["_cookie_hydrated_owner"] = True
        _queue_cookie_set(COOKIE_API_KEY, cleaned, days=API_KEY_COOKIE_DAYS)
        # Ensure owner_id is persisted even for brand-new browsers with empty cookies
        _queue_cookie_set(COOKIE_OWNER_ID, _active_owner_id(), days=OWNER_ID_COOKIE_DAYS)
        st.session_state.api_key_feedback = ("success", msg)
    else:
        st.session_state.api_key_feedback = ("error", msg)


def _clear_api_key() -> None:
    st.session_state.user_google_api_key = ""
    st.session_state["_cookie_hydrated_key"] = True
    _queue_cookie_remove(COOKIE_API_KEY)
    st.session_state.api_key_feedback = ("info", "API key removed from this browser. Your projects stay linked to this browser.")


def _get_owned_project(project_id: str) -> dict[str, Any] | None:
    proj = db.get_project(project_id)
    if not proj:
        return None
    if proj.get("owner_id", "") != _active_owner_id():
        return None
    return proj


_init_state()
_sync_browser_cookies()


def go_projects() -> None:
    st.session_state.view = "projects"
    st.session_state.project_id = None
    st.session_state.chat_id = None
    st.session_state.trigger_pipeline_modal = False
    st.session_state.trigger_create_project = False
    st.session_state.trigger_delete_project_id = None


def go_project(project_id: str) -> None:
    st.session_state.view = "project"
    st.session_state.project_id = project_id
    st.session_state.chat_id = None
    st.session_state.trigger_pipeline_modal = False
    st.session_state.trigger_create_project = False
    st.session_state.trigger_delete_project_id = None


def go_chat(project_id: str, chat_id: str) -> None:
    st.session_state.view = "chat"
    st.session_state.project_id = project_id
    st.session_state.chat_id = chat_id
    st.session_state.trigger_pipeline_modal = False
    st.session_state.trigger_create_project = False
    st.session_state.trigger_delete_project_id = None


def open_pipeline_modal(doc_id: str, tab: str = "Save File", auto_run: bool = False) -> None:
    st.session_state.pipeline_doc_id = doc_id
    st.session_state.pipeline_tab = tab
    st.session_state.selected_chunk_id = None
    st.session_state.chunk_filter = "All"
    st.session_state.trigger_pipeline_modal = True
    st.session_state.auto_run_doc_id = doc_id if auto_run else None


# -------------------- Small Formatting Helpers --------------------

def _fmt_date(iso_str: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%d/%m/%Y")
    except Exception:
        return iso_str[:10]


def _fmt_bytes(num_bytes: int) -> str:
    if num_bytes <= 0:
        return ""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def _source_icon(source_type: str) -> str:
    return {
        "pdf": "📄",
        "docx": "📝",
        "csv": "📊",
    }.get(source_type.lower(), "📎")


def _status_badge_html(status: str) -> str:
    mapping = {
        "ready": ("os-badge-ready", "✓ Ready"),
        "processing": ("os-badge-processing", "⟳ Processing"),
        "queued": ("os-badge-queued", "○ Queued"),
        "failed": ("os-badge-failed", "✕ Failed"),
    }
    cls, label = mapping.get(status, ("os-badge-queued", status.title()))
    return f'<span class="os-badge {cls}">{html.escape(label)}</span>'


def _type_badges_html(types: list[str]) -> str:
    parts = []
    for t in types:
        tl = t.lower()
        if tl == "text":
            cls = "os-badge-text"
        elif tl == "image":
            cls = "os-badge-image"
        elif tl == "table":
            cls = "os-badge-table"
        else:
            cls = "os-badge-queued"
        parts.append(f'<span class="os-badge {cls}">{html.escape(tl)}</span>')
    return " ".join(parts)


def _sanitize_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return cleaned or "document"


def _render_base64_image(img_b64: str, caption: str = "") -> None:
    try:
        raw_bytes = base64.b64decode(img_b64)
        st.image(raw_bytes, caption=caption or None, use_container_width=True)
    except Exception:
        st.caption("Could not decode embedded image.")


# -------------------- Modals (Dialogs) --------------------

_create_project_decorator = _make_dialog(
    "Create new project", large=False, on_dismiss=_dismiss_create_project
)
_pipeline_modal_decorator = _make_dialog(
    "Processing Pipeline", large=True, on_dismiss=_dismiss_pipeline_modal
)
_delete_project_decorator = _make_dialog(
    "Delete project", large=False, on_dismiss=_dismiss_delete_project_modal
)


def _create_project_form_body() -> None:
    st.markdown(
        '<div style="color:#8b92a0;font-size:0.88rem;margin-top:-0.5rem;margin-bottom:0.9rem;">'
        "Start organizing your knowledge</div>",
        unsafe_allow_html=True,
    )
    name = st.text_input(
        "Project name",
        placeholder="e.g., Research Analysis, Meeting Notes...",
        key="new_project_name",
    )
    desc = st.text_area(
        "Description (optional)",
        placeholder="What will this project be about?",
        height=100,
        key="new_project_desc",
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Cancel", use_container_width=True, key="cancel_create_proj"):
            st.session_state.trigger_create_project = False
            st.rerun()
    with c2:
        if st.button("✨ Create project", type="primary", use_container_width=True, key="submit_create_proj"):
            if not name.strip():
                st.warning("Please fill in the project name field.")
            else:
                proj = db.create_project(name=name, description=desc, owner_id=_active_owner_id())
                _queue_cookie_set(COOKIE_OWNER_ID, _active_owner_id(), days=OWNER_ID_COOKIE_DAYS)
                st.session_state.trigger_create_project = False
                go_project(proj["id"])
                st.rerun()
    st.markdown(
        '<div style="color:#6b7280;font-size:0.78rem;text-align:center;margin-top:0.65rem;">'
        "You can add documents and start chatting once your project is created</div>",
        unsafe_allow_html=True,
    )


if _create_project_decorator:
    @_create_project_decorator
    def show_create_project_modal() -> None:
        _create_project_form_body()
else:
    def show_create_project_modal() -> None:
        with st.expander("Create new project", expanded=True):
            _create_project_form_body()


PIPELINE_TAB_LABELS = [
    "Save File",
    "Queued",
    "Partitioning",
    "Chunking",
    "Summarisation",
    "Vectorization & Storage",
    "View Chunks",
]


def _run_ingestion_with_live_ui(doc_id: str) -> None:
    """Execute pipeline.ingest_document while displaying live progress inside the modal."""
    doc = db.get_document(doc_id)
    if not doc:
        return

    st.markdown(
        f'<div class="os-progress-card">'
        f'<div class="os-progress-title">✨ Running Multimodal RAG Pipeline</div>'
        f'<div style="color:#9ca3af;font-size:0.84rem;">Processing {html.escape(doc["name"])}...</div>'
        f"</div>",
        unsafe_allow_html=True,
    )
    status_box = st.empty()
    progress_bar = st.progress(0.05)

    step_weights = {
        "partitioning": 0.2,
        "chunking": 0.35,
        "summarisation": 0.4,
        "vectorization": 0.9,
    }

    def on_progress(step: str, info: dict[str, Any]) -> None:
        msg = info.get("message", "")
        status_label = step.replace("_", " ").title()
        status_box.info(f"**{status_label}:** {msg}")

        latest = db.get_document(doc_id)
        if step == "summarisation" and latest and latest["chunk_count"] > 0:
            frac = latest["summarised_count"] / max(1, latest["chunk_count"])
            progress_bar.progress(min(0.88, 0.35 + 0.50 * frac))
        elif info.get("status") == "completed" and step == "vectorization":
            progress_bar.progress(1.0)
        else:
            progress_bar.progress(step_weights.get(step, 0.25))

    try:
        pipeline.ingest_document(
            doc_id, on_progress=on_progress, api_key=_active_api_key()
        )
        progress_bar.progress(1.0)
        status_box.success("Pipeline completed successfully! Switch to **View Chunks** to inspect.")
        st.session_state.pipeline_tab = "View Chunks"
        st.session_state.auto_run_doc_id = None
    except Exception as exc:
        st.session_state.auto_run_doc_id = None
        status_box.error(f"Pipeline failed: {exc}")


def _render_step_panel(
    title: str,
    subtitle: str,
    step_state: dict[str, Any] | None,
    doc: dict[str, Any],
    step_key: str,
) -> None:
    state = (step_state or {}).get("status", "pending")
    message = (step_state or {}).get("message", "Waiting to start")

    icon = {"completed": "✅", "in_progress": "🔄", "failed": "❌"}.get(state, "⏳")
    st.markdown(
        f'<div style="text-align:center;padding:1.25rem 0 0.4rem 0;">'
        f'<div style="font-size:2.1rem;margin-bottom:0.45rem;">{icon}</div>'
        f'<div style="font-size:1.25rem;font-weight:650;color:#f3f4f6;">{html.escape(title)}</div>'
        f'<div style="font-size:0.88rem;color:#8b92a0;margin-top:0.2rem;">{html.escape(subtitle)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    if step_key == "summarisation":
        total = doc.get("chunk_count", 0)
        done = doc.get("summarised_count", 0)
        if total > 0:
            st.markdown(
                f"""
                <div class="os-progress-card">
                    <div class="os-progress-title">🧠 AI Summarising Progress</div>
                    <div class="os-progress-counter">
                        <div class="os-progress-num">{done} / {total}</div>
                        <div class="os-progress-sub">chunks processed</div>
                    </div>
                    <div style="color:#c084fc;font-size:0.82rem;">{html.escape(message)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(1.0, done / max(1, total)))

    if state == "completed":
        st.markdown(
            f'<div class="os-step-success">✓ {html.escape(message or "Step completed successfully")}</div>',
            unsafe_allow_html=True,
        )
    elif state == "failed":
        st.markdown(
            f'<div class="os-step-fail"><strong>Error:</strong> {html.escape(message)}</div>',
            unsafe_allow_html=True,
        )
    elif state == "in_progress":
        st.info(message or "Processing...")
    else:
        st.caption(message or "Pending previous steps.")


def _render_view_chunks(doc: dict[str, Any]) -> None:
    all_chunks = db.list_chunks(doc["id"])
    if not all_chunks:
        st.markdown(
            '<div class="os-empty">'
            '<div class="os-empty-icon">👁️</div>'
            '<div class="os-empty-title">No chunks available yet</div>'
            '<div class="os-empty-text">Chunks will appear here once processing completes.</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        return

    left_col, right_col = st.columns([1.25, 1.0], gap="medium")

    with left_col:
        h1, h2 = st.columns([2, 1])
        with h1:
            st.markdown(
                '<div style="font-weight:650;font-size:1rem;color:#f3f4f6;">Content Chunks</div>',
                unsafe_allow_html=True,
            )
        filter_choice = st.radio(
            "Filter chunks",
            ["All", "Text", "Image", "Table"],
            horizontal=True,
            label_visibility="collapsed",
            key=f"chunk_filter_{doc['id']}",
        )
        search_q = st.text_input(
            "Search chunks",
            placeholder="Search chunks...",
            label_visibility="collapsed",
            key=f"chunk_search_{doc['id']}",
        )
        filtered = db.list_chunks(doc["id"], content_type=filter_choice, search=search_q)
        with h2:
            st.markdown(
                f'<div style="text-align:right;color:#8b92a0;font-size:0.82rem;padding-top:0.2rem;">'
                f"{len(filtered)} of {len(all_chunks)} chunks</div>",
                unsafe_allow_html=True,
            )

        if not filtered:
            st.caption("No chunks match your current filter.")
            return

        selected_id = st.session_state.get("selected_chunk_id")
        if not any(c["id"] == selected_id for c in filtered):
            selected_id = filtered[0]["id"]
            st.session_state.selected_chunk_id = selected_id

        list_container = st.container(height=420)
        with list_container:
            for chunk in filtered:
                is_active = chunk["id"] == selected_id
                page_label = f"Page {chunk['page_number']}" if chunk.get("page_number") else "Chunk"
                preview = chunk["raw_text"].replace("\n", " ").strip()
                if len(preview) > 190:
                    preview = preview[:190] + "..."
                card_cls = "os-chunk-card os-chunk-card-active" if is_active else "os-chunk-card"
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <div>{_type_badges_html(chunk['types'])} <span style="color:#9ca3af;font-size:0.78rem;margin-left:0.3rem;">{html.escape(page_label)}</span></div>
                            <span style="color:#7c8393;font-size:0.75rem;">{chunk['char_count']} chars</span>
                        </div>
                        <div class="os-chunk-preview">{html.escape(preview)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                btn_label = "✓ Inspecting" if is_active else f"Inspect #{chunk['chunk_index'] + 1}"
                if st.button(
                    btn_label,
                    key=f"select_chunk_{chunk['id']}",
                    use_container_width=True,
                    type="secondary",
                ):
                    st.session_state.selected_chunk_id = chunk["id"]
                    st.rerun()

    with right_col:
        st.markdown(
            '<div style="font-weight:650;font-size:1rem;color:#f3f4f6;border-bottom:1px solid #262a35;padding-bottom:0.5rem;margin-bottom:0.75rem;">'
            "Detail Inspector</div>",
            unsafe_allow_html=True,
        )
        selected_chunk = next((c for c in filtered if c["id"] == selected_id), filtered[0])
        page_str = f"Page {selected_chunk['page_number']}" if selected_chunk.get("page_number") else "N/A"
        ai_tag = (
            '<span class="os-badge os-badge-image">✨ AI Enhanced</span>'
            if selected_chunk.get("has_ai_summary")
            else ""
        )
        st.markdown(
            f'<div style="margin-bottom:0.65rem;">{_type_badges_html(selected_chunk["types"])} '
            f'{ai_tag} '
            f'<span style="color:#8b92a0;font-size:0.8rem;margin-left:0.3rem;">{page_str} • {selected_chunk["char_count"]} chars</span></div>',
            unsafe_allow_html=True,
        )

        tab_names = ["Content"]
        if selected_chunk.get("has_ai_summary"):
            tab_names.append("AI Summary")
        if selected_chunk.get("tables_html"):
            tab_names.append(f"Tables ({len(selected_chunk['tables_html'])})")
        if selected_chunk.get("images_base64"):
            tab_names.append(f"Images ({len(selected_chunk['images_base64'])})")

        detail_tabs = st.tabs(tab_names)
        idx = 0
        with detail_tabs[idx]:
            st.markdown(
                f'<div class="os-inspector-box">{html.escape(selected_chunk["raw_text"] or "(No plain text)")}</div>',
                unsafe_allow_html=True,
            )
        idx += 1

        if selected_chunk.get("has_ai_summary"):
            with detail_tabs[idx]:
                with st.container(height=420, border=True):
                    st.markdown(selected_chunk["enhanced_content"])
            idx += 1

        if selected_chunk.get("tables_html"):
            with detail_tabs[idx]:
                for t_i, t_html in enumerate(selected_chunk["tables_html"], start=1):
                    st.caption(f"Table {t_i}")
                    st.markdown(f'<div class="os-table-wrap">{t_html}</div>', unsafe_allow_html=True)
            idx += 1

        if selected_chunk.get("images_base64"):
            with detail_tabs[idx]:
                for im_i, img_b64 in enumerate(selected_chunk["images_base64"], start=1):
                    _render_base64_image(img_b64, caption=f"Extracted Image {im_i}")


def _pipeline_modal_body(doc_id: str) -> None:
    doc = db.get_document(doc_id)
    if not doc:
        st.warning("Document not found.")
        return

    st.markdown(
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-top:-0.4rem;margin-bottom:0.75rem;">'
        f'<div><span style="font-size:1.05rem;font-weight:650;color:#f3f4f6;">{_source_icon(doc["source_type"])} {html.escape(doc["name"])}</span>'
        f'<div style="font-size:0.8rem;color:#8b92a0;">Processing Pipeline • {html.escape(doc["source_type"].upper())} {_fmt_bytes(doc["file_size"])}</div></div>'
        f'<div>{_status_badge_html(doc["status"])}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    # Trigger pipeline run immediately if requested
    if st.session_state.get("auto_run_doc_id") == doc_id:
        _run_ingestion_with_live_ui(doc_id)
        st.rerun()

    # Action bar for queued / failed / re-run / close
    if doc["status"] in ("queued", "failed"):
        has_saved_chunks = doc["status"] == "failed" and bool(db.list_chunks(doc_id))
        if has_saved_chunks:
            c_vec, c_run, c_close = st.columns([1.6, 1.3, 0.8])
            with c_vec:
                if st.button(
                    "⚡ Retry Vectorization",
                    type="primary",
                    use_container_width=True,
                    key=f"vec_btn_{doc_id}",
                ):
                    with st.spinner("Embedding saved chunks in batches..."):
                        try:
                            pipeline.vectorize_saved_chunks(doc_id, api_key=_active_api_key())
                            st.session_state.pipeline_tab = "View Chunks"
                            st.success("Vectorization completed!")
                        except Exception as exc:
                            st.error(f"Vectorization failed: {exc}")
                    st.rerun()
            with c_run:
                if st.button("↻ Full Re-run", use_container_width=True, key=f"run_btn_{doc_id}"):
                    _run_ingestion_with_live_ui(doc_id)
                    st.rerun()
            with c_close:
                if st.button("Close", key=f"close_pipe_a_{doc_id}", use_container_width=True):
                    _dismiss_pipeline_modal()
                    st.rerun()
        else:
            c_run, c_info, c_close = st.columns([1.2, 2.2, 0.8])
            with c_run:
                if st.button(
                    "▶ Run Pipeline" if doc["status"] == "queued" else "↻ Retry Pipeline",
                    type="primary",
                    use_container_width=True,
                    key=f"run_btn_{doc_id}",
                ):
                    _run_ingestion_with_live_ui(doc_id)
                    st.rerun()
            with c_info:
                if not _has_api_key():
                    st.warning("Enter your Google Gemini API key in the main menu (left sidebar) first.")
            with c_close:
                if st.button("Close", key=f"close_pipe_a_{doc_id}", use_container_width=True):
                    _dismiss_pipeline_modal()
                    st.rerun()
    elif doc["status"] == "ready":
        c_re, _, c_close = st.columns([1.1, 2.3, 0.8])
        with c_re:
            if st.button("↻ Re-process", key=f"rerun_btn_{doc_id}", use_container_width=True):
                _run_ingestion_with_live_ui(doc_id)
                st.rerun()
        with c_close:
            if st.button("Close", key=f"close_pipe_b_{doc_id}", use_container_width=True):
                _dismiss_pipeline_modal()
                st.rerun()
    else:
        _, c_close = st.columns([3.4, 0.8])
        with c_close:
            if st.button("Close", key=f"close_pipe_c_{doc_id}", use_container_width=True):
                _dismiss_pipeline_modal()
                st.rerun()

    # Step navigation tabs
    default_tab = st.session_state.get("pipeline_tab", "Save File")
    if default_tab not in PIPELINE_TAB_LABELS:
        default_tab = "View Chunks" if doc["status"] == "ready" else "Save File"

    active_tab = st.radio(
        "Pipeline Stage",
        PIPELINE_TAB_LABELS,
        index=PIPELINE_TAB_LABELS.index(default_tab),
        horizontal=True,
        label_visibility="collapsed",
        key=f"pipe_nav_{doc_id}",
    )
    st.session_state.pipeline_tab = active_tab
    st.divider()

    steps = doc.get("step_states") or {}
    if active_tab == "Save File":
        _render_step_panel(
            "Save to Local Storage",
            "Storing uploaded source inside local project storage",
            steps.get("upload"),
            doc,
            "upload",
        )
    elif active_tab == "Queued":
        _render_step_panel(
            "Queued",
            "Source registered in SQLite and ready for ingestion",
            steps.get("queued"),
            doc,
            "queued",
        )
    elif active_tab == "Partitioning":
        proj_for_doc = db.get_project(doc["project_id"])
        active_mode = (
            proj_for_doc["settings"].get("pdf_parser_mode", default_pdf_parser_mode())
            if proj_for_doc
            else default_pdf_parser_mode()
        )
        part_desc = (
            "Extracting text, tables, and scanned/visual pages with pdfplumber + Gemini Vision"
            if active_mode == "gemini_vision" or doc["source_type"].lower() != "pdf"
            else "Extracting text, tables, and embedded images with Unstructured.io hi_res"
        )
        _render_step_panel(
            "Partitioning",
            part_desc,
            steps.get("partitioning"),
            doc,
            "partitioning",
        )
    elif active_tab == "Chunking":
        _render_step_panel(
            "Chunking",
            "Grouping elements with title-based semantic chunking",
            steps.get("chunking"),
            doc,
            "chunking",
        )
    elif active_tab == "Summarisation":
        _render_step_panel(
            "Summarisation",
            "Enhancing content with Gemini AI summaries for images and tables",
            steps.get("summarisation"),
            doc,
            "summarisation",
        )
    elif active_tab == "Vectorization & Storage":
        _render_step_panel(
            "Vectorization & Storage",
            "Embedding chunks with Gemini Embeddings and persisting in ChromaDB",
            steps.get("vectorization"),
            doc,
            "vectorization",
        )
    else:
        _render_view_chunks(doc)


if _pipeline_modal_decorator:
    @_pipeline_modal_decorator
    def show_pipeline_modal(doc_id: str) -> None:
        _pipeline_modal_body(doc_id)
else:
    def show_pipeline_modal(doc_id: str) -> None:
        with st.expander("Processing Pipeline", expanded=True):
            _pipeline_modal_body(doc_id)


def _delete_project_modal_body(project_id: str) -> None:
    proj = _get_owned_project(project_id)
    if not proj:
        _dismiss_delete_project_modal()
        st.rerun()
        return

    src_lbl = "source" if proj["document_count"] == 1 else "sources"
    chat_lbl = "chat" if proj["conversation_count"] == 1 else "chats"
    st.markdown(
        f"""
        <div style="color:#d1d5db;font-size:0.93rem;line-height:1.5;margin-top:-0.25rem;">
            Are you sure you want to permanently delete <strong>{html.escape(proj["name"])}</strong>?
        </div>
        <div class="os-step-fail" style="margin-top:0.75rem;margin-bottom:1rem;">
            This will permanently remove <strong>{proj["document_count"]} {src_lbl}</strong>,
            all extracted chunks &amp; ChromaDB embeddings, and
            <strong>{proj["conversation_count"]} {chat_lbl}</strong>. This action cannot be undone.
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Cancel", use_container_width=True, key=f"cancel_del_proj_{project_id}"):
            _dismiss_delete_project_modal()
            st.rerun()
    with c2:
        st.markdown('<div class="os-danger-zone">', unsafe_allow_html=True)
        if st.button(
            "🗑 Delete permanently",
            use_container_width=True,
            key=f"confirm_del_proj_{project_id}",
        ):
            pipeline.delete_project_storage(project_id)
            db.delete_project(project_id)
            go_projects()
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)


if _delete_project_decorator:
    @_delete_project_decorator
    def show_delete_project_modal(project_id: str) -> None:
        _delete_project_modal_body(project_id)
else:
    def show_delete_project_modal(project_id: str) -> None:
        with st.expander("Delete project", expanded=True):
            _delete_project_modal_body(project_id)


# -------------------- Sidebar (Main Menu + BYOK API Key) --------------------

def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            '<div class="os-brand">◈ OpenSlate</div>',
            unsafe_allow_html=True,
        )

        # Bring-Your-Own-Key (BYOK) section right in the main menu
        st.markdown('<div class="os-muted-label" style="margin-top:0.1rem;">Gemini API Key</div>', unsafe_allow_html=True)
        active_key = _active_api_key()
        if active_key:
            st.markdown(
                f'<span class="os-badge os-badge-ready">● Key active ({html.escape(mask_api_key(active_key))})</span>',
                unsafe_allow_html=True,
            )
            st.caption("Saved in your browser cookie (not on server).")
            with st.expander("Change / remove key", expanded=False):
                new_key = st.text_input(
                    "New Gemini API key",
                    type="password",
                    placeholder="Paste new API key...",
                    label_visibility="collapsed",
                    key="sb_replace_api_key",
                )
                k1, k2 = st.columns(2)
                with k1:
                    if st.button("Save", use_container_width=True, key="sb_save_new_key"):
                        _save_and_verify_api_key(new_key)
                        st.rerun()
                with k2:
                    if st.button("Clear", use_container_width=True, key="sb_clear_key"):
                        _clear_api_key()
                        st.rerun()
        else:
            st.markdown(
                '<span class="os-badge os-badge-queued">● API key required</span>',
                unsafe_allow_html=True,
            )
            entered_key = st.text_input(
                "Enter Gemini API key",
                type="password",
                placeholder="Paste your Gemini API key...",
                label_visibility="collapsed",
                key="sb_api_key_input",
            )
            if st.button("✓ Verify & Connect Key", type="primary", use_container_width=True, key="sb_connect_key"):
                _save_and_verify_api_key(entered_key)
                st.rerun()
            st.caption(
                "Free key: [Google AI Studio](https://aistudio.google.com/apikey) • "
                "Saved only in your browser cookie, never on the server."
            )

        fb = st.session_state.get("api_key_feedback")
        if fb:
            kind, msg = fb
            if kind == "success":
                st.success(msg)
            elif kind == "error":
                st.error(msg)
            else:
                st.info(msg)
            st.session_state.api_key_feedback = None

        st.divider()

        if _has_api_key():
            if st.button("＋ New project", use_container_width=True, key="sb_new_project"):
                st.session_state.trigger_create_project = True
                st.rerun()
            if st.button("💼 Projects", use_container_width=True, key="sb_projects"):
                go_projects()
                st.rerun()

            projects = db.list_projects(owner_id=_active_owner_id())
            if projects:
                st.markdown('<div class="os-muted-label">Recent</div>', unsafe_allow_html=True)
                for proj in projects[:8]:
                    active = st.session_state.project_id == proj["id"]
                    label = f"▸ {proj['name']}" if active else f"📁 {proj['name']}"
                    if st.button(
                        label,
                        use_container_width=True,
                        key=f"sb_proj_{proj['id']}",
                        type="secondary",
                    ):
                        go_project(proj["id"])
                        st.rerun()
        else:
            st.caption("Connect your Gemini API key above to unlock projects & chat.")


# -------------------- API Key Welcome Gate --------------------

def render_api_key_gate() -> None:
    st.markdown(
        """
        <div class="os-empty" style="max-width:620px;margin:2.5rem auto 1.25rem auto;padding:2.4rem 1.8rem;">
            <div class="os-empty-icon">🔑</div>
            <div class="os-empty-title" style="font-size:1.35rem;">Connect your Google Gemini API Key</div>
            <div class="os-empty-text" style="max-width:460px;margin-top:0.5rem;">
                OpenSlate uses <strong>Bring Your Own Key (BYOK)</strong> so everyone on this public app uses their own quota and gets an isolated private workspace.
                Your key is saved only in your <strong>browser cookie</strong> (so you stay signed in across refreshes) and is <strong>never stored on the server</strong>.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _, mid, _ = st.columns([0.8, 2.0, 0.8])
    with mid:
        main_key = st.text_input(
            "Google Gemini API Key",
            type="password",
            placeholder="Paste your key (e.g., AIza... or AQ....)",
            key="main_api_key_input",
        )
        if st.button("✨ Verify & Unlock OpenSlate", type="primary", use_container_width=True, key="main_connect_key"):
            _save_and_verify_api_key(main_key)
            st.rerun()
        st.markdown(
            '<div style="text-align:center;color:#8b92a0;font-size:0.84rem;margin-top:0.65rem;">'
            'Need a free key? <a href="https://aistudio.google.com/apikey" target="_blank" style="color:#60a5fa;">Create one at Google AI Studio</a>'
            "</div>",
            unsafe_allow_html=True,
        )


# -------------------- Page 1: Projects Dashboard --------------------

def render_projects_page() -> None:
    all_projects = db.list_projects(owner_id=_active_owner_id())
    h_left, h_right = st.columns([3.2, 1.3])
    with h_left:
        st.markdown('<h1 class="os-page-title">Projects</h1>', unsafe_allow_html=True)
        count = len(all_projects)
        st.markdown(
            f'<div class="os-subtitle">{count} project{"s" if count != 1 else ""}</div>',
            unsafe_allow_html=True,
        )
    with h_right:
        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        if st.button("＋ Create new", type="primary", use_container_width=True, key="btn_create_new_top"):
            st.session_state.trigger_create_project = True
            st.rerun()

    s_col, t_col = st.columns([5, 1])
    with s_col:
        search = st.text_input(
            "Search projects",
            placeholder="Search projects...",
            label_visibility="collapsed",
            key="projects_search_input",
        )
    with t_col:
        mode = st.radio(
            "Layout",
            ["⊞", "☰"],
            horizontal=True,
            label_visibility="collapsed",
            index=0 if st.session_state.project_view_mode == "grid" else 1,
            key="projects_layout_toggle",
        )
        st.session_state.project_view_mode = "grid" if mode == "⊞" else "list"

    projects = db.list_projects(search=search, owner_id=_active_owner_id())

    st.markdown('<div class="os-section-label">Recent projects</div>', unsafe_allow_html=True)
    if not projects:
        st.markdown(
            """
            <div class="os-empty">
                <div class="os-empty-icon">📁</div>
                <div class="os-empty-title">No projects yet</div>
                <div class="os-empty-text">Create your first project to organize documents, inspect multimodal chunks, and chat with your knowledge base.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _, mid, _ = st.columns([1.0, 1.8, 1.0])
        with mid:
            if st.button("＋ Create your first project", type="primary", use_container_width=True):
                st.session_state.trigger_create_project = True
                st.rerun()
        return

    if st.session_state.project_view_mode == "grid":
        cols = st.columns(3, gap="medium")
        for i, proj in enumerate(projects):
            with cols[i % 3]:
                desc_snippet = (
                    f'<div class="os-project-meta" style="margin-top:0.35rem;">{html.escape(proj["description"][:85])}</div>'
                    if proj["description"]
                    else ""
                )
                src_lbl = "source" if proj["document_count"] == 1 else "sources"
                chat_lbl = "chat" if proj["conversation_count"] == 1 else "chats"
                st.markdown(
                    f"""
                    <div class="os-card" style="margin-bottom:0.45rem;">
                        <div class="os-project-icon">📁</div>
                        <div class="os-project-name">{html.escape(proj["name"])}</div>
                        <div class="os-project-meta">{_fmt_date(proj["created_at"])} • {proj["document_count"]} {src_lbl} • {proj["conversation_count"]} {chat_lbl}</div>
                        {desc_snippet}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("Open project", key=f"open_proj_card_{proj['id']}", use_container_width=True):
                    go_project(proj["id"])
                    st.rerun()
                st.markdown('<div class="os-danger-zone">', unsafe_allow_html=True)
                if st.button(
                    "🗑 Delete",
                    key=f"del_proj_card_{proj['id']}",
                    use_container_width=True,
                    help=f"Delete {proj['name']}",
                ):
                    request_delete_project(proj["id"])
                    st.rerun()
                st.markdown("</div>", unsafe_allow_html=True)
    else:
        for proj in projects:
            src_lbl = "source" if proj["document_count"] == 1 else "sources"
            chat_lbl = "chat" if proj["conversation_count"] == 1 else "chats"
            c1, c2, c3 = st.columns([3.6, 1.0, 0.9])
            with c1:
                st.markdown(
                    f"""
                    <div class="os-card" style="padding:0.8rem 1.1rem;margin-bottom:0.4rem;">
                        <span style="font-size:1rem;margin-right:0.5rem;">📁</span>
                        <strong style="color:#f3f4f6;">{html.escape(proj["name"])}</strong>
                        <span class="os-project-meta" style="margin-left:0.75rem;">{_fmt_date(proj["created_at"])} • {proj["document_count"]} {src_lbl} • {proj["conversation_count"]} {chat_lbl}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
                if st.button("Open", key=f"open_proj_row_{proj['id']}", use_container_width=True):
                    go_project(proj["id"])
                    st.rerun()
            with c3:
                st.markdown("<div style='height:0.35rem;'></div><div class='os-danger-zone'>", unsafe_allow_html=True)
                if st.button(
                    "🗑 Delete",
                    key=f"del_proj_row_{proj['id']}",
                    use_container_width=True,
                    help=f"Delete {proj['name']}",
                ):
                    request_delete_project(proj["id"])
                    st.rerun()
                st.markdown("</div>", unsafe_allow_html=True)


# -------------------- Page 2: Project Detail Workspace --------------------

def _handle_file_upload(project_id: str, uploaded_file: Any) -> None:
    file_bytes = uploaded_file.getvalue()
    if len(file_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"File exceeds the {MAX_UPLOAD_MB} MB limit.")
        return

    ext = Path(uploaded_file.name).suffix.lower().lstrip(".")
    if ext not in ("pdf", "docx", "csv"):
        st.error("Only PDF, DOCX, and CSV files are supported.")
        return

    upload_dir = get_project_upload_dir(project_id)
    safe_name = _sanitize_filename(uploaded_file.name)
    dest = upload_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{safe_name}"
    dest.write_bytes(file_bytes)

    doc = db.create_document(
        project_id=project_id,
        name=uploaded_file.name,
        source_type=ext,
        source_location=str(dest),
        file_size=len(file_bytes),
    )
    open_pipeline_modal(doc["id"], tab="Summarisation", auto_run=True)
    st.rerun()


def render_project_page(project_id: str) -> None:
    project = _get_owned_project(project_id)
    if not project:
        go_projects()
        st.rerun()
        return

    main_col, kb_col = st.columns([1.95, 1.35], gap="large")

    # -------- Left/Center Column: Conversations --------
    with main_col:
        h_left, h_right = st.columns([3.2, 1.35])
        with h_left:
            st.markdown(
                f'<h1 class="os-page-title">{html.escape(project["name"])}</h1>',
                unsafe_allow_html=True,
            )
            desc_text = project["description"] or "Project knowledge base & multimodal conversations"
            st.markdown(f'<div class="os-subtitle">{html.escape(desc_text)}</div>', unsafe_allow_html=True)
        with h_right:
            st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
            if st.button("＋ New conversation", type="primary", use_container_width=True, key="btn_new_conv_top"):
                conv = db.create_conversation(project_id)
                go_chat(project_id, conv["id"])
                st.rerun()

        conversations = db.list_conversations(project_id)
        st.markdown(
            f'<div class="os-section-label">Conversations <span class="os-count-pill">{len(conversations)}</span></div>',
            unsafe_allow_html=True,
        )

        if not conversations:
            st.markdown(
                """
                <div class="os-empty">
                    <div class="os-empty-icon">💬</div>
                    <div class="os-empty-title">No conversations yet</div>
                    <div class="os-empty-text">Start your first conversation in this project to analyze documents and get insights from your AI assistant.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            _, mid, _ = st.columns([1.1, 1.4, 1.1])
            with mid:
                if st.button("＋ Start first conversation", type="primary", use_container_width=True, key="btn_first_conv"):
                    conv = db.create_conversation(project_id)
                    go_chat(project_id, conv["id"])
                    st.rerun()
        else:
            for conv in conversations:
                c_info, c_open, c_del = st.columns([3.2, 1.0, 0.7])
                with c_info:
                    st.markdown(
                        f"""
                        <div class="os-card" style="padding:0.85rem 1.05rem;margin-bottom:0.45rem;">
                            <div style="font-weight:600;color:#f3f4f6;">💬 {html.escape(conv["title"])}</div>
                            <div class="os-project-meta" style="margin-top:0.15rem;">{conv["message_count"]} messages • Updated {_fmt_date(conv["updated_at"])}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with c_open:
                    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
                    if st.button("Open", key=f"open_conv_{conv['id']}", use_container_width=True):
                        go_chat(project_id, conv["id"])
                        st.rerun()
                with c_del:
                    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
                    if st.button("🗑", key=f"del_conv_{conv['id']}", use_container_width=True, help="Delete conversation"):
                        db.delete_conversation(conv["id"])
                        st.rerun()

    # -------- Right Column: Knowledge Base Sidebar --------
    with kb_col:
        st.markdown('<div class="os-kb-header">📘 Knowledge Base</div>', unsafe_allow_html=True)
        docs_tab, settings_tab = st.tabs(["📄 Documents", "⚙️ Settings"])

        with docs_tab:
            st.markdown('<div style="font-size:0.86rem;font-weight:600;color:#d1d5db;margin-bottom:0.4rem;">Add Sources</div>', unsafe_allow_html=True)
            uploaded = st.file_uploader(
                "Drop files or click to upload (PDF, DOCX, CSV • Max 50MB)",
                type=["pdf", "docx", "csv"],
                key=f"uploader_{project_id}",
                help="Max 50MB. Supports multimodal PDFs (text + tables + images), DOCX, and CSV.",
            )
            if uploaded is not None:
                if st.button("⬆ Upload & Process", type="primary", use_container_width=True, key=f"btn_proc_file_{project_id}"):
                    _handle_file_upload(project_id, uploaded)

            documents = db.list_documents(project_id)
            st.markdown(
                f'<div class="os-section-label" style="margin-top:1.1rem;">Sources <span class="os-count-pill">{len(documents)}</span></div>',
                unsafe_allow_html=True,
            )

            if not documents:
                st.caption("No sources added yet.")
            else:
                for doc in documents:
                    meta_parts = [doc["source_type"].upper()]
                    if doc["chunk_count"] > 0:
                        meta_parts.append(f"{doc['chunk_count']} {'chunk' if doc['chunk_count'] == 1 else 'chunks'}")
                    if doc["file_size"] > 0:
                        meta_parts.append(_fmt_bytes(doc["file_size"]))

                    st.markdown(
                        f"""
                        <div class="os-card" style="padding:0.75rem 0.9rem;margin-bottom:0.35rem;">
                            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.4rem;">
                                <div style="font-size:0.86rem;font-weight:600;color:#f3f4f6;overflow-wrap:break-word;">
                                    {_source_icon(doc["source_type"])} {html.escape(doc["name"])}
                                </div>
                                {_status_badge_html(doc["status"])}
                            </div>
                            <div class="os-project-meta" style="margin-top:0.25rem;">{" • ".join(meta_parts)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    b1, b2 = st.columns([2.8, 1.0])
                    with b1:
                        lbl = "Chunks & Pipeline" if doc["status"] == "ready" else "Open Pipeline"
                        if st.button(lbl, key=f"inspect_doc_{doc['id']}", use_container_width=True):
                            open_pipeline_modal(
                                doc["id"],
                                tab="View Chunks" if doc["status"] == "ready" else "Save File",
                            )
                            st.rerun()
                    with b2:
                        if st.button("🗑", key=f"del_doc_{doc['id']}", use_container_width=True, help="Delete source"):
                            pipeline.delete_document_vectors(
                                project_id,
                                doc["id"],
                                embedding_model=project["settings"].get("embedding_model", DEFAULT_EMBEDDING_MODEL),
                                api_key=_active_api_key(),
                            )
                            # Delete local uploaded file
                            try:
                                p = Path(doc["source_location"])
                                if p.exists():
                                    p.unlink()
                            except Exception:
                                pass
                            db.delete_document(doc["id"])
                            st.rerun()

        with settings_tab:
            s = project["settings"]
            st.caption("Configure chunking, retrieval, and Gemini models for this project.")
            top_k = st.number_input("Retrieval top-k chunks", min_value=1, max_value=15, value=int(s["top_k"]))
            max_chars = st.number_input(
                "Max characters per chunk", min_value=500, max_value=8000, step=100, value=int(s["max_characters"])
            )
            new_after = st.number_input(
                "New chunk after N chars", min_value=300, max_value=7500, step=100, value=int(s["new_after_n_chars"])
            )
            combine_under = st.number_input(
                "Combine text under N chars", min_value=0, max_value=2000, step=50, value=int(s["combine_text_under_n_chars"])
            )
            chat_model = st.text_input("Gemini chat model", value=s.get("chat_model", DEFAULT_CHAT_MODEL))
            emb_model = st.text_input("Gemini embedding model", value=s.get("embedding_model", DEFAULT_EMBEDDING_MODEL))
            parser_options = ["gemini_vision", "hi_res"]
            current_parser = s.get("pdf_parser_mode", default_pdf_parser_mode())
            if current_parser not in parser_options:
                current_parser = "gemini_vision"
            pdf_parser_mode = st.selectbox(
                "PDF parser mode",
                options=parser_options,
                index=parser_options.index(current_parser),
                format_func=lambda m: (
                    "Hybrid pdfplumber + Gemini Vision (Cloud)"
                    if m == "gemini_vision"
                    else "Unstructured hi_res (Local / High-RAM)"
                ),
                help="Hybrid mode extracts bordered HTML tables with pdfplumber, uses title-based semantic chunking, and routes scanned/image pages to Gemini Vision (~150 MB RAM). Use hi_res on local/high-RAM servers with unstructured installed.",
            )
            delay_s = st.number_input(
                "Delay between AI summary calls (s)",
                min_value=0.0,
                max_value=10.0,
                step=0.5,
                value=float(s.get("request_delay_seconds", 1.5)),
            )

            if st.button("💾 Save settings", type="primary", use_container_width=True, key=f"save_set_{project_id}"):
                safe_max = int(max_chars)
                safe_new_after = min(int(new_after), safe_max)
                db.update_project_settings(
                    project_id,
                    {
                        "top_k": int(top_k),
                        "max_characters": safe_max,
                        "new_after_n_chars": safe_new_after,
                        "combine_text_under_n_chars": int(combine_under),
                        "chat_model": chat_model.strip() or DEFAULT_CHAT_MODEL,
                        "embedding_model": emb_model.strip() or DEFAULT_EMBEDDING_MODEL,
                        "request_delay_seconds": float(delay_s),
                        "pdf_parser_mode": pdf_parser_mode,
                    },
                )
                st.success("Settings saved.")

            st.divider()
            st.markdown('<div class="os-danger-zone">', unsafe_allow_html=True)
            if st.button("🗑 Delete project", use_container_width=True, key=f"del_proj_{project_id}"):
                request_delete_project(project_id)
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)


# -------------------- Page 3: Chat View --------------------

def _render_sources_expander(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    with st.expander(f"📎 Sources & Retrieved Chunks ({len(sources)})", expanded=False):
        chunk_ids = [s.get("chunk_id") for s in sources if s.get("chunk_id")]
        full_chunks = {c["id"]: c for c in db.get_chunks_by_ids(chunk_ids)}

        for idx, src in enumerate(sources, start=1):
            cid = src.get("chunk_id")
            chunk = full_chunks.get(cid)
            page_label = f"Page {src['page_number']}" if src.get("page_number") else "Chunk"
            st.markdown(
                f"**{idx}. {src.get('document_name', 'Source')}** ({page_label}) "
                f"{_type_badges_html(src.get('types', ['text']))}",
                unsafe_allow_html=True,
            )
            if chunk:
                with st.container():
                    st.caption(chunk["raw_text"][:500] + ("..." if len(chunk["raw_text"]) > 500 else ""))
                    for t_html in chunk.get("tables_html", []):
                        st.markdown(f'<div class="os-table-wrap">{t_html}</div>', unsafe_allow_html=True)
                    if chunk.get("images_base64"):
                        img_cols = st.columns(min(3, len(chunk["images_base64"])))
                        for im_i, b64 in enumerate(chunk["images_base64"]):
                            with img_cols[im_i % len(img_cols)]:
                                _render_base64_image(b64, caption=f"Image {im_i + 1}")
            else:
                st.caption(src.get("preview", ""))
            st.divider()


def render_chat_page(project_id: str, chat_id: str) -> None:
    project = _get_owned_project(project_id)
    conv = db.get_conversation(chat_id)
    if not project or not conv or conv.get("project_id") != project_id:
        go_projects()
        st.rerun()
        return

    # Header bar (mirrors Screenshot 1)
    h_back, h_title, h_docs = st.columns([0.85, 3.8, 1.35])
    with h_back:
        if st.button("← Back", use_container_width=True, key="chat_back_btn"):
            go_project(project_id)
            st.rerun()
    with h_title:
        st.markdown(
            f'<div style="padding:0.15rem 0;">'
            f'<div style="font-size:1.08rem;font-weight:650;color:#f3f4f6;">💬 {html.escape(conv["title"])}</div>'
            f'<div style="font-size:0.78rem;color:#8b92a0;">{html.escape(project["name"])} • Project Chat</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with h_docs:
        ready_count = sum(1 for d in db.list_documents(project_id) if d["status"] == "ready")
        st.markdown(
            f'<div style="text-align:right;padding-top:0.35rem;">'
            f'<span class="os-badge {"os-badge-ready" if ready_count > 0 else "os-badge-queued"}">'
            f'{ready_count} ready source{"s" if ready_count != 1 else ""}</span></div>',
            unsafe_allow_html=True,
        )

    st.divider()

    messages = db.list_messages(chat_id)
    if not messages:
        st.markdown(
            """
            <div class="os-empty" style="margin:3rem auto;max-width:600px;">
                <div class="os-empty-icon">📄</div>
                <div class="os-empty-title">Start a conversation</div>
                <div class="os-empty-text">Ask me anything about your documents and I'll help you find the answers using text, tables, and images.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for msg in messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("sources"):
                    _render_sources_expander(msg["sources"])

    # Bottom chat input
    prompt = st.chat_input("Ask me anything about your documents...")
    if prompt:
        # Auto-title chat on first message if it still has default "Chat #XXXX" title
        if not messages and re.match(r"^Chat #\d+$", conv["title"]):
            new_title = prompt.strip()[:48] + ("..." if len(prompt.strip()) > 48 else "")
            db.rename_conversation(chat_id, new_title)

        db.add_message(chat_id, "user", prompt)
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching knowledge base and generating answer with Gemini..."):
                try:
                    answer_text, sources = pipeline.answer_question(
                        project_id=project_id,
                        query=prompt,
                        chat_history=messages,
                        api_key=_active_api_key(),
                    )
                except Exception as exc:
                    answer_text = f"Sorry, I encountered an error while generating the answer:\n\n`{exc}`"
                    sources = []
            st.markdown(answer_text)
            if sources:
                _render_sources_expander(sources)

        db.add_message(chat_id, "assistant", answer_text, sources=sources)
        st.rerun()


# -------------------- Main Router --------------------

render_sidebar()

if not _has_api_key():
    render_api_key_gate()
elif st.session_state.view == "projects":
    render_projects_page()
elif st.session_state.view == "project" and st.session_state.project_id:
    render_project_page(st.session_state.project_id)
elif st.session_state.view == "chat" and st.session_state.project_id and st.session_state.chat_id:
    render_chat_page(st.session_state.project_id, st.session_state.chat_id)
else:
    go_projects()
    render_projects_page()

# Render active modals on top (only when key is connected)
if _has_api_key():
    if st.session_state.get("trigger_create_project"):
        show_create_project_modal()
    elif st.session_state.get("trigger_delete_project_id"):
        show_delete_project_modal(st.session_state.trigger_delete_project_id)
    elif st.session_state.get("trigger_pipeline_modal") and st.session_state.get("pipeline_doc_id"):
        show_pipeline_modal(st.session_state.pipeline_doc_id)
