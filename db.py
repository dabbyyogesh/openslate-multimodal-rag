"""SQLite persistence layer for OpenSlate projects, sources, chunks, and chats."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from config import (
    DB_PATH,
    DEFAULT_CHAT_MODEL,
    DEFAULT_COMBINE_UNDER_N_CHARS,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MAX_CHARS,
    DEFAULT_NEW_AFTER_N_CHARS,
    DEFAULT_TOP_K,
    default_pdf_parser_mode,
)

PIPELINE_STEPS = [
    "upload",
    "queued",
    "partitioning",
    "chunking",
    "summarisation",
    "vectorization",
    "done",
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create database tables if they do not already exist."""
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                owner_id TEXT NOT NULL DEFAULT '',
                settings_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                name TEXT NOT NULL,
                source_type TEXT NOT NULL,
                source_location TEXT NOT NULL,
                file_size INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'queued',
                current_step TEXT NOT NULL DEFAULT 'upload',
                step_states_json TEXT NOT NULL DEFAULT '{}',
                element_count INTEGER NOT NULL DEFAULT 0,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                summarised_count INTEGER NOT NULL DEFAULT 0,
                error_message TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                project_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                page_number INTEGER,
                content_types_json TEXT NOT NULL,
                enhanced_content TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                tables_html_json TEXT NOT NULL DEFAULT '[]',
                images_base64_json TEXT NOT NULL DEFAULT '[]',
                char_count INTEGER NOT NULL DEFAULT 0,
                has_ai_summary INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
                FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );
            """
        )
        # Safely migrate existing databases created before owner_id isolation
        cols = [r["name"] for r in conn.execute("PRAGMA table_info(projects)").fetchall()]
        if "owner_id" not in cols:
            conn.execute("ALTER TABLE projects ADD COLUMN owner_id TEXT NOT NULL DEFAULT ''")


def default_settings() -> dict[str, Any]:
    return {
        "top_k": DEFAULT_TOP_K,
        "max_characters": DEFAULT_MAX_CHARS,
        "new_after_n_chars": DEFAULT_NEW_AFTER_N_CHARS,
        "combine_text_under_n_chars": DEFAULT_COMBINE_UNDER_N_CHARS,
        "chat_model": DEFAULT_CHAT_MODEL,
        "embedding_model": DEFAULT_EMBEDDING_MODEL,
        "request_delay_seconds": 1.5,
        "pdf_parser_mode": default_pdf_parser_mode(),
    }


def _row_to_project(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    saved = json.loads(data.pop("settings_json") or "{}")
    merged = default_settings()
    merged.update(saved)
    data["settings"] = merged
    return data


def _row_to_document(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["step_states"] = json.loads(data.pop("step_states_json") or "{}")
    return data


def _row_to_chunk(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["types"] = json.loads(data.pop("content_types_json") or '["text"]')
    data["tables_html"] = json.loads(data.pop("tables_html_json") or "[]")
    data["images_base64"] = json.loads(data.pop("images_base64_json") or "[]")
    data["has_ai_summary"] = bool(data["has_ai_summary"])
    return data


def _row_to_message(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["sources"] = json.loads(data.pop("sources_json") or "[]")
    return data


# -------------------- Projects --------------------

def create_project(name: str, description: str = "", owner_id: str = "") -> dict[str, Any]:
    now = utc_now_iso()
    project_id = str(uuid.uuid4())
    settings = default_settings()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO projects (id, name, description, owner_id, settings_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (project_id, name.strip(), description.strip(), owner_id.strip(), json.dumps(settings), now, now),
        )
    return get_project(project_id)  # type: ignore[return-value]


def list_projects(search: str = "", owner_id: str | None = None) -> list[dict[str, Any]]:
    with get_conn() as conn:
        query = """
            SELECT p.*,
                   (SELECT COUNT(*) FROM documents d WHERE d.project_id = p.id) AS document_count,
                   (SELECT COUNT(*) FROM conversations c WHERE c.project_id = p.id) AS conversation_count
            FROM projects p
        """
        clauses: list[str] = []
        params: list[Any] = []
        if owner_id is not None:
            clauses.append("p.owner_id = ?")
            params.append(owner_id.strip())
        if search.strip():
            clauses.append("(lower(p.name) LIKE ? OR lower(p.description) LIKE ?)")
            like = f"%{search.strip().lower()}%"
            params.extend([like, like])
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY p.updated_at DESC"
        rows = conn.execute(query, params).fetchall()
    return [_row_to_project(r) for r in rows]


def get_project(project_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT p.*,
                   (SELECT COUNT(*) FROM documents d WHERE d.project_id = p.id) AS document_count,
                   (SELECT COUNT(*) FROM conversations c WHERE c.project_id = p.id) AS conversation_count
            FROM projects p
            WHERE p.id = ?
            """,
            (project_id,),
        ).fetchone()
    return _row_to_project(row) if row else None


def update_project_settings(project_id: str, settings: dict[str, Any]) -> None:
    merged = default_settings()
    merged.update(settings)
    with get_conn() as conn:
        conn.execute(
            "UPDATE projects SET settings_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(merged), utc_now_iso(), project_id),
        )


def delete_project(project_id: str) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))


# -------------------- Documents --------------------

def create_document(
    project_id: str,
    name: str,
    source_type: str,
    source_location: str,
    file_size: int = 0,
) -> dict[str, Any]:
    now = utc_now_iso()
    doc_id = str(uuid.uuid4())
    step_states = {
        "upload": {"status": "completed", "message": "Saved to local storage successfully"},
        "queued": {"status": "completed", "message": "Ready for multimodal pipeline"},
        "partitioning": {"status": "pending", "message": "Waiting to start"},
        "chunking": {"status": "pending", "message": "Waiting to start"},
        "summarisation": {"status": "pending", "message": "Waiting to start"},
        "vectorization": {"status": "pending", "message": "Waiting to start"},
    }
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO documents (
                id, project_id, name, source_type, source_location, file_size,
                status, current_step, step_states_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'queued', 'queued', ?, ?, ?)
            """,
            (
                doc_id,
                project_id,
                name,
                source_type,
                source_location,
                file_size,
                json.dumps(step_states),
                now,
                now,
            ),
        )
        conn.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (now, project_id))
    return get_document(doc_id)  # type: ignore[return-value]


def list_documents(project_id: str) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM documents WHERE project_id = ? ORDER BY created_at DESC",
            (project_id,),
        ).fetchall()
    return [_row_to_document(r) for r in rows]


def get_document(document_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
    return _row_to_document(row) if row else None


def update_document_progress(
    document_id: str,
    *,
    status: str | None = None,
    current_step: str | None = None,
    step_states: dict[str, Any] | None = None,
    element_count: int | None = None,
    chunk_count: int | None = None,
    summarised_count: int | None = None,
    error_message: str | None = None,
) -> None:
    fields: list[str] = ["updated_at = ?"]
    values: list[Any] = [utc_now_iso()]

    if status is not None:
        fields.append("status = ?")
        values.append(status)
    if current_step is not None:
        fields.append("current_step = ?")
        values.append(current_step)
    if step_states is not None:
        fields.append("step_states_json = ?")
        values.append(json.dumps(step_states))
    if element_count is not None:
        fields.append("element_count = ?")
        values.append(element_count)
    if chunk_count is not None:
        fields.append("chunk_count = ?")
        values.append(chunk_count)
    if summarised_count is not None:
        fields.append("summarised_count = ?")
        values.append(summarised_count)
    if error_message is not None:
        fields.append("error_message = ?")
        values.append(error_message)

    values.append(document_id)
    with get_conn() as conn:
        conn.execute(f"UPDATE documents SET {', '.join(fields)} WHERE id = ?", values)


def delete_document(document_id: str) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))


# -------------------- Chunks --------------------

def replace_document_chunks(document_id: str, project_id: str, chunks_data: list[dict[str, Any]]) -> None:
    now = utc_now_iso()
    with get_conn() as conn:
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
        conn.executemany(
            """
            INSERT INTO chunks (
                id, document_id, project_id, chunk_index, page_number,
                content_types_json, enhanced_content, raw_text,
                tables_html_json, images_base64_json, char_count,
                has_ai_summary, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    c["id"],
                    document_id,
                    project_id,
                    c["chunk_index"],
                    c.get("page_number"),
                    json.dumps(c.get("types", ["text"])),
                    c["enhanced_content"],
                    c["raw_text"],
                    json.dumps(c.get("tables_html", [])),
                    json.dumps(c.get("images_base64", [])),
                    len(c["raw_text"]),
                    1 if c.get("has_ai_summary") else 0,
                    now,
                )
                for c in chunks_data
            ],
        )


def list_chunks(
    document_id: str,
    content_type: str = "all",
    search: str = "",
) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM chunks WHERE document_id = ? ORDER BY chunk_index ASC",
            (document_id,),
        ).fetchall()
    chunks = [_row_to_chunk(r) for r in rows]

    ctype = content_type.lower()
    if ctype != "all":
        chunks = [c for c in chunks if ctype in c["types"]]

    if search.strip():
        needle = search.strip().lower()
        chunks = [
            c
            for c in chunks
            if needle in c["raw_text"].lower() or needle in c["enhanced_content"].lower()
        ]
    return chunks


def get_chunks_by_ids(chunk_ids: list[str]) -> list[dict[str, Any]]:
    if not chunk_ids:
        return []
    placeholders = ",".join("?" for _ in chunk_ids)
    with get_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT c.*, d.name AS document_name, d.source_type AS source_type
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE c.id IN ({placeholders})
            """,
            chunk_ids,
        ).fetchall()
    by_id = {r["id"]: _row_to_chunk(r) for r in rows}
    return [by_id[cid] for cid in chunk_ids if cid in by_id]


# -------------------- Conversations & Messages --------------------

def create_conversation(project_id: str, title: str | None = None) -> dict[str, Any]:
    now = utc_now_iso()
    conv_id = str(uuid.uuid4())
    short_num = int(conv_id.replace("-", "")[:4], 16) % 9000 + 1000
    final_title = (title or "").strip() or f"Chat #{short_num}"
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO conversations (id, project_id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (conv_id, project_id, final_title, now, now),
        )
        conn.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (now, project_id))
    return get_conversation(conv_id)  # type: ignore[return-value]


def list_conversations(project_id: str) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT c.*,
                   (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count
            FROM conversations c
            WHERE c.project_id = ?
            ORDER BY c.updated_at DESC
            """,
            (project_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_conversation(conversation_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT c.*,
                   (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count
            FROM conversations c
            WHERE c.id = ?
            """,
            (conversation_id,),
        ).fetchone()
    return dict(row) if row else None


def rename_conversation(conversation_id: str, title: str) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
            (title.strip(), utc_now_iso(), conversation_id),
        )


def delete_conversation(conversation_id: str) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))


def add_message(
    conversation_id: str,
    role: str,
    content: str,
    sources: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    now = utc_now_iso()
    msg_id = str(uuid.uuid4())
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO messages (id, conversation_id, role, content, sources_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (msg_id, conversation_id, role, content, json.dumps(sources or []), now),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, conversation_id),
        )
    return {
        "id": msg_id,
        "conversation_id": conversation_id,
        "role": role,
        "content": content,
        "sources": sources or [],
        "created_at": now,
    }


def list_messages(conversation_id: str) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
            (conversation_id,),
        ).fetchall()
    return [_row_to_message(r) for r in rows]
