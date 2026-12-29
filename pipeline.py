"""Multimodal RAG ingestion & retrieval pipeline powered by Unstructured, Gemini, and ChromaDB.

Faithfully mirrors the logic from multi_modal_rag.ipynb and extends it to support:
- PDF (hi_res with images & HTML tables, graceful fallback to fast strategy)
- DOCX (with HTML table inference)
- CSV (structured HTML table extraction)
- Website URL (HTML fetch & partition)
"""

from __future__ import annotations

import base64
import csv
import html
import io
import json
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import db
from config import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_COMBINE_UNDER_N_CHARS,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MAX_CHARS,
    DEFAULT_NEW_AFTER_N_CHARS,
    DEFAULT_TOP_K,
    default_pdf_parser_mode,
    get_google_api_key,
    get_project_chroma_dir,
)

ProgressCallback = Callable[[str, dict[str, Any]], None]


# -------------------- Gemini Helpers --------------------

def _require_api_key(api_key: str | None = None) -> str:
    key = (api_key or "").strip() or get_google_api_key()
    if not key:
        raise ValueError(
            "Missing Google Gemini API key! Please enter your own API key in the main menu "
            "(left sidebar) first. You can get a free key at https://aistudio.google.com/apikey."
        )
    return key


def validate_gemini_api_key(api_key: str, chat_model: str = DEFAULT_CHAT_MODEL) -> tuple[bool, str]:
    """Quickly verify a user-supplied Gemini API key without storing it anywhere."""
    cleaned = (api_key or "").strip()
    if len(cleaned) < 15:
        return False, "API key looks too short. Please paste your full key from Google AI Studio."
    try:
        llm = get_gemini_llm(model_name=chat_model, temperature=0, api_key=cleaned)
        llm.invoke("Reply with OK")
        return True, "API key verified successfully!"
    except Exception as exc:
        msg = str(exc)
        if "API_KEY_INVALID" in msg.upper() or "401" in msg or "403" in msg or "INVALID" in msg.upper():
            return False, "Invalid or unauthorized API key. Please check your key in Google AI Studio."
        return False, f"Could not verify API key: {msg[:180]}"


def get_gemini_llm(
    model_name: str = DEFAULT_CHAT_MODEL,
    temperature: float = 0,
    api_key: str | None = None,
):
    from langchain_google_genai import ChatGoogleGenerativeAI

    resolved_key = _require_api_key(api_key)
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        google_api_key=resolved_key,
        timeout=90,
    )


def get_gemini_embeddings(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    api_key: str | None = None,
):
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    resolved_key = _require_api_key(api_key)
    return GoogleGenerativeAIEmbeddings(
        model=model_name,
        google_api_key=resolved_key,
    )


def extract_response_text(response: Any) -> str:
    """Safely extract plain text from LangChain Gemini responses."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(parts).strip()
    return str(content)


def invoke_with_retry(llm: Any, messages: list[Any], max_retries: int = 4, base_delay: float = 5.0):
    """Invoke Gemini with exponential backoff on free-tier rate limits / transient errors."""
    retry_tokens = ("429", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED")
    for attempt in range(max_retries):
        try:
            return llm.invoke(messages)
        except Exception as exc:
            err_str = str(exc).upper()
            if attempt < max_retries - 1 and any(tok in err_str for tok in retry_tokens):
                wait_time = base_delay * (2 ** attempt)
                time.sleep(wait_time)
            else:
                raise


# -------------------- Lightweight Pure-Python + Gemini Vision Parsers --------------------

def _split_text_to_chunks(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[str]:
    """Split text cleanly by paragraphs/lines without cutting words in half."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    parts: list[str] = []
    paragraphs = re.split(r"\n{2,}", cleaned)
    current = ""
    for para in paragraphs:
        p = para.strip()
        if not p:
            continue
        if len(p) > max_chars:
            if current:
                parts.append(current.strip())
                current = ""
            # Fallback to line split, then hard slice
            line_buf = ""
            for line in p.splitlines():
                if len(line_buf) + len(line) + 1 <= max_chars:
                    line_buf = f"{line_buf}\n{line}".strip()
                else:
                    if line_buf:
                        parts.append(line_buf)
                    if len(line) > max_chars:
                        for i in range(0, len(line), max_chars):
                            parts.append(line[i : i + max_chars])
                        line_buf = ""
                    else:
                        line_buf = line
            if line_buf:
                parts.append(line_buf)
        elif len(current) + len(p) + 2 <= max_chars:
            current = f"{current}\n\n{p}".strip()
        else:
            if current:
                parts.append(current.strip())
            current = p
    if current:
        parts.append(current.strip())
    return parts


def _render_pdf_page_jpeg_b64(pdf_path: Path, page_index: int, max_width: int = 1280) -> str:
    """Render a single PDF page to a compact JPEG base64 string with minimal RAM."""
    import pypdfium2 as pdfium

    pdf_doc = pdfium.PdfDocument(str(pdf_path))
    try:
        page = pdf_doc[page_index]
        bitmap = page.render(scale=1.5)
        pil_img = bitmap.to_pil().convert("RGB")
        if pil_img.width > max_width:
            ratio = max_width / float(pil_img.width)
            pil_img = pil_img.resize((max_width, max(1, int(pil_img.height * ratio))))
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=78, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        bitmap.close()
        page.close()
        return b64
    finally:
        pdf_doc.close()


def _transcribe_page_with_gemini(
    image_b64: str,
    page_num: int,
    chat_model: str,
    api_key: str,
) -> tuple[str, list[str]]:
    """Use Gemini Vision to transcribe a scanned/visual PDF page + extract HTML tables."""
    from langchain_core.messages import HumanMessage

    llm = get_gemini_llm(model_name=chat_model, temperature=0, api_key=api_key)
    prompt = (
        f"Analyze Page {page_num} of this document image accurately.\n"
        "1. Transcribe ALL visible text, headings, numbers, dates, and footnotes verbatim.\n"
        "2. If there are ANY tables, reproduce each table accurately as valid HTML "
        "(using <table>, <thead>, <tbody>, <tr>, <th>, <td>).\n"
        "3. If there are charts, diagrams, stamps, or figures, describe their exact content "
        "and data points thoroughly.\n"
        "Do not omit rows, columns, or small print."
    )
    message = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
        ]
    )
    response = invoke_with_retry(llm, [message])
    text_out = extract_response_text(response)
    tables_html = re.findall(r"<table[\s\S]*?</table>", text_out, flags=re.IGNORECASE)
    return text_out, tables_html


def _page_has_substantial_images(page: Any, min_bytes: int = 15000) -> bool:
    """Return True if a PDF page contains non-trivial embedded images (not tiny icons/stamps)."""
    try:
        imgs = getattr(page, "images", None)
        if not imgs:
            return False
        for img in imgs:
            data = getattr(img, "data", b"")
            if data and len(data) >= min_bytes:
                return True
    except Exception:
        return False
    return False


def _ingest_lightweight_source(
    doc: dict[str, Any],
    settings: dict[str, Any],
    api_key: str,
    emit: Callable[..., None],
    update_summarised: Callable[[int], None],
) -> list[dict[str, Any]]:
    """Ultra-low-RAM ingestion path for PDF (Gemini Vision), DOCX, CSV, and URL."""
    stype = doc["source_type"].lower()
    src = doc["source_location"]
    max_chars = int(settings.get("max_characters", DEFAULT_MAX_CHARS))
    chat_model = settings.get("chat_model", DEFAULT_CHAT_MODEL)
    delay = float(settings.get("request_delay_seconds", 1.5))

    raw_items: list[dict[str, Any]] = []
    element_count = 0

    if stype == "pdf":
        from pypdf import PdfReader

        file_path = Path(src)
        if not file_path.exists():
            raise FileNotFoundError(f"PDF not found at: {file_path}")
        reader = PdfReader(str(file_path))
        total_pages = len(reader.pages)
        element_count = total_pages
        vision_pages = 0

        # Step 1: Partition text per page + flag pages needing Gemini Vision
        page_drafts: list[dict[str, Any]] = []
        for idx, page in enumerate(reader.pages):
            pnum = idx + 1
            text = (page.extract_text() or "").strip()
            needs_vision = len(text) < 150 or _page_has_substantial_images(page)
            page_drafts.append(
                {
                    "page_number": pnum,
                    "page_index": idx,
                    "text": text,
                    "needs_vision": needs_vision,
                }
            )

        vision_total = sum(1 for p in page_drafts if p["needs_vision"])
        emit(
            "partitioning",
            "completed",
            f"Read {total_pages} PDF pages with lightweight pypdf "
            f"({vision_total} scanned/visual page{'s' if vision_total != 1 else ''} queued for Gemini Vision)",
            element_count=total_pages,
        )

        # Step 2: Chunk text pages cleanly (while reserving 1 chunk per vision page)
        for p in page_drafts:
            if p["needs_vision"]:
                raw_items.append(
                    {
                        "page_number": p["page_number"],
                        "page_index": p["page_index"],
                        "text": p["text"],
                        "tables": [],
                        "images": [],
                        "needs_vision": True,
                        "types": ["text", "image"],
                    }
                )
            else:
                for piece in _split_text_to_chunks(p["text"], max_chars=max_chars):
                    raw_items.append(
                        {
                            "page_number": p["page_number"],
                            "text": piece,
                            "tables": [],
                            "images": [],
                            "needs_vision": False,
                            "types": ["text"],
                        }
                    )

        emit(
            "chunking",
            "completed",
            f"Created {len(raw_items)} chunks (max {max_chars} chars, low-RAM mode)",
            chunk_count=len(raw_items),
            summarised_count=0,
        )

        # Step 3: Run Gemini Vision on scanned / image pages only
        processed: list[dict[str, Any]] = []
        total_chunks = len(raw_items)
        for idx, item in enumerate(raw_items):
            cur = idx + 1
            if item["needs_vision"]:
                emit(
                    "summarisation",
                    "in_progress",
                    f"Processing chunk {cur}/{total_chunks} (Gemini Vision on Page {item['page_number']}...)",
                    summarised_count=idx,
                )
                try:
                    img_b64 = _render_pdf_page_jpeg_b64(file_path, item["page_index"])
                    vision_text, tables_html = _transcribe_page_with_gemini(
                        img_b64, item["page_number"], chat_model=chat_model, api_key=api_key
                    )
                    item["images"] = [img_b64]
                    item["tables"] = tables_html
                    item_types = ["text", "image"]
                    if tables_html:
                        item_types.append("table")
                    item["types"] = item_types
                    combined_raw = (
                        f"{item['text']}\n\n{vision_text}".strip() if item["text"] else vision_text
                    )
                    processed.append(
                        {
                            "id": str(uuid.uuid4()),
                            "chunk_index": idx,
                            "page_number": item["page_number"],
                            "types": item_types,
                            "enhanced_content": vision_text or combined_raw,
                            "raw_text": combined_raw,
                            "tables_html": tables_html,
                            "images_base64": [img_b64],
                            "has_ai_summary": True,
                        }
                    )
                    vision_pages += 1
                    if delay > 0:
                        time.sleep(delay)
                except Exception as exc:
                    fallback = item["text"] or f"[Page {item['page_number']} image analysis failed: {exc}]"
                    processed.append(
                        {
                            "id": str(uuid.uuid4()),
                            "chunk_index": idx,
                            "page_number": item["page_number"],
                            "types": ["text"],
                            "enhanced_content": fallback,
                            "raw_text": fallback,
                            "tables_html": [],
                            "images_base64": [],
                            "has_ai_summary": False,
                        }
                    )
            else:
                emit(
                    "summarisation",
                    "in_progress",
                    f"Processing chunk {cur}/{total_chunks} (text page)",
                    summarised_count=idx,
                )
                processed.append(
                    {
                        "id": str(uuid.uuid4()),
                        "chunk_index": idx,
                        "page_number": item["page_number"],
                        "types": ["text"],
                        "enhanced_content": item["text"],
                        "raw_text": item["text"],
                        "tables_html": [],
                        "images_base64": [],
                        "has_ai_summary": False,
                    }
                )
            update_summarised(cur)

        emit(
            "summarisation",
            "completed",
            f"Processed {total_chunks}/{total_chunks} chunks ({vision_pages} pages analyzed with Gemini Vision)",
            summarised_count=total_chunks,
        )
        return processed

    if stype == "docx":
        import docx as python_docx

        file_path = Path(src)
        if not file_path.exists():
            raise FileNotFoundError(f"DOCX not found at: {file_path}")
        d = python_docx.Document(str(file_path))
        paragraphs = [p.text.strip() for p in d.paragraphs if p.text and p.text.strip()]
        tables_html: list[str] = []
        for tbl in d.tables:
            rows = [[cell.text.strip() for cell in row.cells] for row in tbl.rows]
            if not rows:
                continue
            thead = "<thead><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in rows[0]) + "</tr></thead>"
            tbody = "".join(
                "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>"
                for r in rows[1:]
            )
            tables_html.append(f"<table>{thead}<tbody>{tbody}</tbody></table>")
        element_count = len(paragraphs) + len(tables_html)
        emit("partitioning", "completed", f"Extracted {len(paragraphs)} paragraphs & {len(tables_html)} tables (python-docx)", element_count=element_count)

        for piece in _split_text_to_chunks("\n\n".join(paragraphs), max_chars=max_chars):
            raw_items.append({"text": piece, "tables": [], "types": ["text"]})
        for t_i, t_html in enumerate(tables_html, start=1):
            raw_items.append({"text": f"Table {t_i}:\n{re.sub('<[^>]+>', ' ', t_html)}", "tables": [t_html], "types": ["text", "table"]})

    elif stype == "csv":
        file_path = Path(src)
        if not file_path.exists():
            raise FileNotFoundError(f"CSV not found at: {file_path}")
        with open(file_path, "r", encoding="utf-8", errors="replace", newline="") as f:
            all_rows = list(csv.reader(f))
        if not all_rows:
            raise ValueError("CSV file is empty.")
        header = all_rows[0]
        data_rows = all_rows[1:]
        batch_rows = 40
        element_count = len(data_rows) or 1
        for start in range(0, max(1, len(data_rows)), batch_rows):
            chunk_rows = data_rows[start : start + batch_rows]
            thead = "<thead><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in header) + "</tr></thead>"
            tbody = "".join(
                "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>"
                for r in chunk_rows
            )
            t_html = f"<table>{thead}<tbody>{tbody}</tbody></table>"
            raw_lines = [", ".join(header)] + [", ".join(r) for r in chunk_rows]
            raw_items.append({"text": "\n".join(raw_lines), "tables": [t_html], "types": ["text", "table"]})
        emit("partitioning", "completed", f"Parsed {len(data_rows)} CSV rows into {len(raw_items)} table chunk(s)", element_count=element_count)

    elif stype == "url":
        from bs4 import BeautifulSoup

        raw_html = _fetch_url_html(src)
        soup = BeautifulSoup(raw_html, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
            tag.decompose()
        tables_html = [str(t) for t in soup.find_all("table")[:10]]
        page_text = soup.get_text(separator="\n", strip=True)
        if not page_text:
            raise ValueError("No readable text found at this URL.")
        element_count = len(page_text.splitlines())
        emit("partitioning", "completed", f"Extracted {element_count} lines & {len(tables_html)} tables from webpage", element_count=element_count)
        for piece in _split_text_to_chunks(page_text, max_chars=max_chars):
            raw_items.append({"text": piece, "tables": [], "types": ["text"]})
        for t_html in tables_html:
            raw_items.append({"text": re.sub("<[^>]+>", " ", t_html)[:max_chars], "tables": [t_html], "types": ["text", "table"]})
    else:
        raise ValueError(f"Unsupported source type: {stype}")

    if not raw_items:
        raise ValueError("No readable content was extracted from this source.")

    emit("chunking", "completed", f"Created {len(raw_items)} chunks (lightweight mode)", chunk_count=len(raw_items), summarised_count=0)

    processed = []
    total_chunks = len(raw_items)
    ai_count = 0
    for idx, item in enumerate(raw_items):
        cur = idx + 1
        has_tables = bool(item["tables"])
        emit(
            "summarisation",
            "in_progress",
            f"Processing chunk {cur}/{total_chunks}" + (" (creating Gemini summary...)" if has_tables else " (text only)"),
            summarised_count=idx,
        )
        if has_tables:
            enhanced = create_ai_enhanced_summary(item["text"], item["tables"], [], chat_model=chat_model, api_key=api_key)
            ai_count += 1
            if delay > 0:
                time.sleep(delay)
        else:
            enhanced = item["text"]
        processed.append(
            {
                "id": str(uuid.uuid4()),
                "chunk_index": idx,
                "page_number": 1,
                "types": item["types"],
                "enhanced_content": enhanced,
                "raw_text": item["text"],
                "tables_html": item["tables"],
                "images_base64": [],
                "has_ai_summary": has_tables,
            }
        )
        update_summarised(cur)

    emit("summarisation", "completed", f"Processed {total_chunks}/{total_chunks} chunks ({ai_count} AI-enhanced)", summarised_count=total_chunks)
    return processed


def _has_unstructured() -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec("unstructured") is not None
    except Exception:
        return False


# -------------------- Unstructured Source Partitioning (Local hi_res) --------------------

def _csv_to_html_table(file_path: Path, max_rows: int = 200) -> str:
    rows: list[list[str]] = []
    with open(file_path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        for idx, row in enumerate(reader):
            if idx > max_rows:
                break
            rows.append(row)
    if not rows:
        return ""
    header = rows[0]
    body = rows[1:]
    thead = "<thead><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in header) + "</tr></thead>"
    tbody_rows = [
        "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>"
        for row in body
    ]
    return "<table>" + thead + "<tbody>" + "".join(tbody_rows) + "</tbody></table>"


def _fetch_url_html(url: str, timeout: int = 20) -> str:
    import requests

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0 Safari/537.36"
        )
    }
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def partition_source(source_type: str, source_location: str) -> tuple[list[Any], str]:
    """Partition PDF, DOCX, CSV, or website URL into Unstructured elements.

    Returns (elements, note_message).
    """
    note = ""
    stype = source_type.lower()

    if stype == "pdf":
        file_path = Path(source_location)
        if not file_path.exists():
            raise FileNotFoundError(f"PDF not found at: {file_path}")
        from unstructured.partition.pdf import partition_pdf

        try:
            elements = partition_pdf(
                filename=str(file_path),
                strategy="hi_res",
                infer_table_structure=True,
                extract_image_block_types=["Image"],
                extract_image_block_to_payload=True,
            )
            note = f"Extracted {len(elements)} elements using hi_res strategy"
        except Exception as hi_res_err:
            # Graceful fallback if Poppler/Tesseract/models fail on a given PDF
            elements = partition_pdf(filename=str(file_path), strategy="fast")
            note = (
                f"Extracted {len(elements)} elements using fast fallback "
                f"(hi_res unavailable: {str(hi_res_err)[:140]})"
            )
        return elements, note

    if stype == "docx":
        file_path = Path(source_location)
        if not file_path.exists():
            raise FileNotFoundError(f"DOCX not found at: {file_path}")
        from unstructured.partition.docx import partition_docx

        elements = partition_docx(
            filename=str(file_path),
            infer_table_structure=True,
        )
        return elements, f"Extracted {len(elements)} elements from DOCX"

    if stype == "csv":
        file_path = Path(source_location)
        if not file_path.exists():
            raise FileNotFoundError(f"CSV not found at: {file_path}")
        try:
            from unstructured.partition.csv import partition_csv

            elements = partition_csv(filename=str(file_path))
            note = f"Extracted {len(elements)} table elements from CSV"
        except Exception:
            from unstructured.documents.elements import Table

            table_html = _csv_to_html_table(file_path)
            raw_text = file_path.read_text(encoding="utf-8", errors="replace")
            el = Table(text=raw_text[:20000])
            el.metadata.text_as_html = table_html
            elements = [el]
            note = "Parsed CSV directly into structured HTML table"
        return elements, note

    if stype == "url":
        from unstructured.partition.html import partition_html

        raw_html = _fetch_url_html(source_location)
        elements = partition_html(text=raw_html, skip_headers_and_footers=True)
        return elements, f"Extracted {len(elements)} elements from webpage"

    raise ValueError(f"Unsupported source type: {source_type}")


# -------------------- Chunking & Multimodal Analysis --------------------

def create_chunks(
    elements: list[Any],
    max_characters: int = DEFAULT_MAX_CHARS,
    new_after_n_chars: int = DEFAULT_NEW_AFTER_N_CHARS,
    combine_text_under_n_chars: int = DEFAULT_COMBINE_UNDER_N_CHARS,
) -> list[Any]:
    from unstructured.chunking.title import chunk_by_title

    return chunk_by_title(
        elements,
        max_characters=int(max_characters),
        new_after_n_chars=int(new_after_n_chars),
        combine_text_under_n_chars=int(combine_text_under_n_chars),
    )


def separate_content_types(chunk: Any) -> dict[str, Any]:
    """Analyze text, tables, images, and page number inside a chunk."""
    content_data: dict[str, Any] = {
        "text": getattr(chunk, "text", str(chunk)),
        "tables": [],
        "images": [],
        "types": ["text"],
        "page_number": None,
    }

    metadata = getattr(chunk, "metadata", None)
    if metadata is not None:
        content_data["page_number"] = getattr(metadata, "page_number", None)

        orig_elements = getattr(metadata, "orig_elements", None) or []
        for element in orig_elements:
            element_type = type(element).__name__
            el_meta = getattr(element, "metadata", None)

            if content_data["page_number"] is None and el_meta is not None:
                content_data["page_number"] = getattr(el_meta, "page_number", None)

            if element_type == "Table":
                content_data["types"].append("table")
                table_html = getattr(el_meta, "text_as_html", None) or getattr(element, "text", "")
                if table_html:
                    content_data["tables"].append(table_html)

            elif element_type == "Image":
                img_b64 = getattr(el_meta, "image_base64", None)
                if img_b64:
                    content_data["types"].append("image")
                    content_data["images"].append(img_b64)

        # Standalone Table chunk (e.g., CSV or large table)
        if type(chunk).__name__ == "Table" and not content_data["tables"]:
            table_html = getattr(metadata, "text_as_html", None) or content_data["text"]
            content_data["types"].append("table")
            content_data["tables"].append(table_html)

    # Deduplicate preserving display order: text, table, image
    seen = set()
    ordered_types: list[str] = []
    for t in content_data["types"]:
        if t not in seen:
            seen.add(t)
            ordered_types.append(t)
    content_data["types"] = ordered_types
    return content_data


def create_ai_enhanced_summary(
    text: str,
    tables: list[str],
    images: list[str],
    chat_model: str = DEFAULT_CHAT_MODEL,
    api_key: str | None = None,
) -> str:
    """Create searchable AI summary for mixed-content chunks using Google Gemini."""
    from langchain_core.messages import HumanMessage

    try:
        llm = get_gemini_llm(model_name=chat_model, temperature=0, api_key=api_key)

        prompt_text = f"""You are creating a searchable description for document content retrieval.

CONTENT TO ANALYZE:
TEXT CONTENT:
{text}

"""
        if tables:
            prompt_text += "TABLES:\n"
            for i, table in enumerate(tables):
                prompt_text += f"Table {i + 1}:\n{table}\n\n"

        prompt_text += """YOUR TASK:
Generate a comprehensive, searchable description that covers:

1. Key facts, numbers, and data points from text and tables
2. Main topics and concepts discussed
3. Questions this content could answer
4. Visual content analysis (charts, diagrams, patterns in images)
5. Alternative search terms users might use

Make it detailed and searchable - prioritize findability over brevity.

SEARCHABLE DESCRIPTION:"""

        message_content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        for image_base64 in images:
            message_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                }
            )

        response = invoke_with_retry(llm, [HumanMessage(content=message_content)])
        return extract_response_text(response)
    except Exception:
        summary = f"{text[:300]}..." if len(text) > 300 else text
        if tables:
            summary += f" [Contains {len(tables)} table(s)]"
        if images:
            summary += f" [Contains {len(images)} image(s)]"
        return summary


# -------------------- Vector Store --------------------

def get_vector_store(
    project_id: str,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    api_key: str | None = None,
):
    from langchain_chroma import Chroma

    persist_dir = get_project_chroma_dir(project_id)
    embeddings = get_gemini_embeddings(model_name=embedding_model, api_key=api_key)
    return Chroma(
        collection_name=f"project_{project_id.replace('-', '_')}",
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )


def delete_document_vectors(
    project_id: str,
    document_id: str,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    api_key: str | None = None,
) -> None:
    """Best-effort removal of a document's vectors from ChromaDB."""
    try:
        persist_dir = get_project_chroma_dir(project_id)
        if not any(persist_dir.iterdir()):
            return
        store = get_vector_store(project_id, embedding_model=embedding_model, api_key=api_key)
        store.delete(where={"document_id": document_id})
    except Exception:
        pass


def delete_project_storage(project_id: str) -> None:
    """Delete uploaded files and ChromaDB directory for a project."""
    from config import CHROMA_DIR, UPLOADS_DIR

    for folder in (UPLOADS_DIR / project_id, CHROMA_DIR / f"project_{project_id}"):
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)


def _embed_and_store_batches(
    project_id: str,
    document_id: str,
    doc_name: str,
    chunks: list[dict[str, Any]],
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 40,
    on_batch: Callable[[int, int], None] | None = None,
    api_key: str | None = None,
) -> int:
    """Embed and store chunks in ChromaDB in rate-limit-safe batches with retry."""
    from langchain_core.documents import Document

    delete_document_vectors(
        project_id, document_id, embedding_model=embedding_model, api_key=api_key
    )
    store = get_vector_store(project_id, embedding_model=embedding_model, api_key=api_key)

    total = len(chunks)
    retry_tokens = ("429", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED")

    for start in range(0, total, batch_size):
        batch = chunks[start : start + batch_size]
        lc_docs = [
            Document(
                page_content=c["enhanced_content"],
                metadata={
                    "chunk_id": c["id"],
                    "document_id": document_id,
                    "project_id": project_id,
                    "source_name": doc_name,
                    "page_number": int(c["page_number"]) if c["page_number"] is not None else -1,
                    "types": ",".join(c["types"]),
                },
            )
            for c in batch
        ]
        ids = [c["id"] for c in batch]

        for attempt in range(5):
            try:
                store.add_documents(documents=lc_docs, ids=ids)
                break
            except Exception as exc:
                err_str = str(exc).upper()
                if attempt < 4 and any(tok in err_str for tok in retry_tokens):
                    # Free-tier embed quota is 100 req/min, so wait generously before retrying
                    wait_s = 65.0 if "PERMINUTE" in err_str or "MINUTE" in err_str or "RESOURCE_EXHAUSTED" in err_str else 10.0 * (2 ** attempt)
                    if on_batch:
                        on_batch(start, total)
                    time.sleep(wait_s)
                else:
                    raise

        done = min(start + batch_size, total)
        if on_batch:
            on_batch(done, total)
        # Keep comfortably under Gemini free-tier 100 embed requests/min
        if done < total:
            time.sleep(28.0)

    return total


def vectorize_saved_chunks(
    document_id: str,
    on_progress: ProgressCallback | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Re-run only the vectorization step using chunks already stored in SQLite."""
    resolved_key = _require_api_key(api_key)
    doc = db.get_document(document_id)
    if not doc:
        raise ValueError(f"Document {document_id} not found.")
    project = db.get_project(doc["project_id"])
    if not project:
        raise ValueError(f"Project {doc['project_id']} not found.")
    chunks = db.list_chunks(document_id)
    if not chunks:
        raise ValueError("No saved chunks found for this document. Run full pipeline first.")

    embedding_model = project["settings"].get("embedding_model", DEFAULT_EMBEDDING_MODEL)
    step_states = dict(doc.get("step_states") or {})

    def emit(status: str, message: str, error_message: str = "") -> None:
        step_states["vectorization"] = {"status": status, "message": message}
        doc_status = "ready" if status == "completed" else ("failed" if status == "failed" else "processing")
        db.update_document_progress(
            document_id,
            status=doc_status,
            current_step="vectorization",
            step_states=step_states,
            error_message=error_message,
        )
        if on_progress:
            on_progress("vectorization", {"status": status, "message": message})

    try:
        emit("in_progress", f"Embedding {len(chunks)} chunks in batches with {embedding_model}...")
        _embed_and_store_batches(
            project_id=project["id"],
            document_id=document_id,
            doc_name=doc["name"],
            chunks=chunks,
            embedding_model=embedding_model,
            on_batch=lambda d, t: emit("in_progress", f"Embedded {d}/{t} chunks with {embedding_model}..."),
            api_key=resolved_key,
        )
        emit("completed", f"Stored {len(chunks)} embedded chunks in local ChromaDB")
        return db.get_document(document_id) or doc
    except Exception as exc:
        emit("failed", str(exc), error_message=str(exc))
        raise


# -------------------- Full Ingestion Orchestrator --------------------

def ingest_document(
    document_id: str,
    on_progress: ProgressCallback | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Run the full 6-step multimodal RAG pipeline for a queued document."""
    resolved_key = _require_api_key(api_key)
    doc = db.get_document(document_id)
    if not doc:
        raise ValueError(f"Document {document_id} not found.")
    project = db.get_project(doc["project_id"])
    if not project:
        raise ValueError(f"Project {doc['project_id']} not found.")

    settings = project["settings"]
    chat_model = settings.get("chat_model", DEFAULT_CHAT_MODEL)
    embedding_model = settings.get("embedding_model", DEFAULT_EMBEDDING_MODEL)
    delay = float(settings.get("request_delay_seconds", 1.5))
    pdf_parser_mode = settings.get("pdf_parser_mode", default_pdf_parser_mode())

    step_states = dict(doc.get("step_states") or {})
    for key in ("upload", "queued"):
        step_states.setdefault(key, {"status": "completed", "message": "Completed"})

    def emit(step: str, status: str, message: str, **extra: Any) -> None:
        step_states[step] = {"status": status, "message": message}
        doc_status = "processing"
        if status == "failed":
            doc_status = "failed"
        elif step == "vectorization" and status == "completed":
            doc_status = "ready"
        db.update_document_progress(
            document_id,
            status=doc_status,
            current_step=step,
            step_states=step_states,
            **extra,
        )
        if on_progress:
            on_progress(step, {"status": status, "message": message, **extra})

    try:
        use_lightweight = (
            (doc["source_type"].lower() == "pdf" and pdf_parser_mode == "gemini_vision")
            or not _has_unstructured()
        )

        if use_lightweight:
            emit("partitioning", "in_progress", f"Extracting {doc['source_type'].upper()} in lightweight mode...")
            processed_chunks = _ingest_lightweight_source(
                doc=doc,
                settings=settings,
                api_key=resolved_key,
                emit=emit,
                update_summarised=lambda n: db.update_document_progress(document_id, summarised_count=n),
            )
        else:
            # 1. Partitioning (Unstructured hi_res)
            emit("partitioning", "in_progress", f"Extracting elements from {doc['source_type'].upper()} source...")
            try:
                elements, note = partition_source(doc["source_type"], doc["source_location"])
                if not elements:
                    raise ValueError("No readable content was extracted from this source.")
                emit("partitioning", "completed", note, element_count=len(elements))

                # 2. Chunking
                emit("chunking", "in_progress", "Creating title-based semantic chunks...")
                raw_chunks = create_chunks(
                    elements,
                    max_characters=settings.get("max_characters", DEFAULT_MAX_CHARS),
                    new_after_n_chars=settings.get("new_after_n_chars", DEFAULT_NEW_AFTER_N_CHARS),
                    combine_text_under_n_chars=settings.get(
                        "combine_text_under_n_chars", DEFAULT_COMBINE_UNDER_N_CHARS
                    ),
                )
                if not raw_chunks:
                    raise ValueError("Chunking produced zero chunks.")
                emit(
                    "chunking",
                    "completed",
                    f"Created {len(raw_chunks)} chunks (max {settings.get('max_characters', DEFAULT_MAX_CHARS)} chars)",
                    chunk_count=len(raw_chunks),
                    summarised_count=0,
                )

                # 3. AI Summarisation (Gemini Vision for tables/images)
                processed_chunks = []
                total_chunks = len(raw_chunks)
                ai_summary_count = 0

                for idx, raw_chunk in enumerate(raw_chunks):
                    current_num = idx + 1
                    content_data = separate_content_types(raw_chunk)
                    has_multimodal = bool(content_data["tables"] or content_data["images"])

                    emit(
                        "summarisation",
                        "in_progress",
                        f"Processing chunk {current_num}/{total_chunks}"
                        + (" (creating Gemini summary...)" if has_multimodal else " (text only)"),
                        summarised_count=idx,
                    )

                    if has_multimodal:
                        enhanced_content = create_ai_enhanced_summary(
                            content_data["text"],
                            content_data["tables"],
                            content_data["images"],
                            chat_model=chat_model,
                            api_key=resolved_key,
                        )
                        ai_summary_count += 1
                        if delay > 0:
                            time.sleep(delay)
                    else:
                        enhanced_content = content_data["text"]

                    processed_chunks.append(
                        {
                            "id": str(uuid.uuid4()),
                            "chunk_index": idx,
                            "page_number": content_data["page_number"],
                            "types": content_data["types"],
                            "enhanced_content": enhanced_content,
                            "raw_text": content_data["text"],
                            "tables_html": content_data["tables"],
                            "images_base64": content_data["images"],
                            "has_ai_summary": has_multimodal,
                        }
                    )
                    db.update_document_progress(document_id, summarised_count=current_num)

                emit(
                    "summarisation",
                    "completed",
                    f"Processed {total_chunks}/{total_chunks} chunks ({ai_summary_count} AI-enhanced for tables/images)",
                    summarised_count=total_chunks,
                )
            except (ImportError, MemoryError):
                # Automatic safety net to lightweight Gemini Vision parser on low-RAM hosts
                processed_chunks = _ingest_lightweight_source(
                    doc=doc,
                    settings=settings,
                    api_key=resolved_key,
                    emit=emit,
                    update_summarised=lambda n: db.update_document_progress(document_id, summarised_count=n),
                )

        # Save full multimodal chunks to SQLite
        db.replace_document_chunks(document_id, project["id"], processed_chunks)

        # 4. Vectorization & Storage in ChromaDB (batched for Gemini free-tier 100 RPM)
        emit(
            "vectorization",
            "in_progress",
            f"Generating embeddings with {embedding_model} in rate-limit-safe batches...",
        )
        _embed_and_store_batches(
            project_id=project["id"],
            document_id=document_id,
            doc_name=doc["name"],
            chunks=processed_chunks,
            embedding_model=embedding_model,
            on_batch=lambda done, total: emit(
                "vectorization",
                "in_progress",
                f"Embedded {done}/{total} chunks with {embedding_model}...",
            ),
            api_key=resolved_key,
        )

        emit(
            "vectorization",
            "completed",
            f"Stored {len(processed_chunks)} embedded chunks in local ChromaDB",
            error_message="",
        )
        return db.get_document(document_id) or doc

    except Exception as exc:
        err_msg = str(exc)
        current = db.get_document(document_id)
        failed_step = current["current_step"] if current else "partitioning"
        emit(failed_step, "failed", err_msg, error_message=err_msg)
        raise


# -------------------- Retrieval & Multimodal Answer Generation --------------------

def answer_question(
    project_id: str,
    query: str,
    chat_history: list[dict[str, Any]] | None = None,
    api_key: str | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Retrieve relevant multimodal chunks and generate a grounded answer via Gemini."""
    from langchain_core.messages import HumanMessage

    resolved_key = _require_api_key(api_key)
    project = db.get_project(project_id)
    if not project:
        raise ValueError("Project not found.")

    settings = project["settings"]
    top_k = int(settings.get("top_k", DEFAULT_TOP_K))
    chat_model = settings.get("chat_model", DEFAULT_CHAT_MODEL)
    embedding_model = settings.get("embedding_model", DEFAULT_EMBEDDING_MODEL)

    # Check if project has any ready documents
    ready_docs = [d for d in db.list_documents(project_id) if d["status"] == "ready"]
    if not ready_docs:
        return (
            "No processed documents are available in this project's Knowledge Base yet. "
            "Please upload a file (PDF, DOCX, CSV) or add a website URL first.",
            [],
        )

    store = get_vector_store(project_id, embedding_model=embedding_model, api_key=resolved_key)
    results = store.similarity_search(query, k=top_k)

    chunk_ids = [r.metadata.get("chunk_id") for r in results if r.metadata.get("chunk_id")]
    chunks = db.get_chunks_by_ids(chunk_ids)

    if not chunks:
        return (
            "I don't have enough information to answer that question based on the provided documents.",
            [],
        )

    # Build recent chat context (last 6 messages)
    history_text = ""
    if chat_history:
        recent = chat_history[-6:]
        lines = []
        for m in recent:
            role_label = "User" if m["role"] == "user" else "Assistant"
            lines.append(f"{role_label}: {m['content'][:500]}")
        history_text = "RECENT CONVERSATION:\n" + "\n".join(lines) + "\n\n"

    prompt_text = (
        f"{history_text}"
        f"Based on the following documents, please answer this question: {query}\n\n"
        "CONTENT TO ANALYZE:\n"
    )

    for i, chunk in enumerate(chunks):
        page_label = f"Page {chunk['page_number']}" if chunk.get("page_number") else "N/A"
        prompt_text += f"--- Document {i + 1} ({chunk.get('document_name', 'Source')}, {page_label}) ---\n"
        if chunk["raw_text"]:
            prompt_text += f"TEXT:\n{chunk['raw_text']}\n\n"
        if chunk["tables_html"]:
            prompt_text += "TABLES:\n"
            for j, table in enumerate(chunk["tables_html"]):
                prompt_text += f"Table {j + 1}:\n{table}\n\n"
        prompt_text += "\n"

    prompt_text += (
        "Please provide a clear, comprehensive answer using the text, tables, and images above. "
        "Note: Extracted HTML tables may occasionally omit a cell or row—always cross-check table HTML "
        "against the accompanying TEXT field in each document chunk before concluding a value is missing. "
        "Cite document names and page numbers where helpful. If the documents don't contain "
        'sufficient information to answer the question, say "I don\'t have enough information to '
        'answer that question based on the provided documents."\n\nANSWER:'
    )

    message_content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for chunk in chunks:
        for image_base64 in chunk.get("images_base64", []):
            message_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                }
            )

    llm = get_gemini_llm(model_name=chat_model, temperature=0, api_key=resolved_key)
    response = invoke_with_retry(llm, [HumanMessage(content=message_content)])
    answer_text = extract_response_text(response)

    # Return compact source payload for UI citations (tables & images fetched on display if needed)
    sources_payload = [
        {
            "chunk_id": c["id"],
            "document_id": c["document_id"],
            "document_name": c.get("document_name", "Document"),
            "page_number": c.get("page_number"),
            "types": c["types"],
            "char_count": c["char_count"],
            "preview": c["raw_text"][:280],
            "table_count": len(c.get("tables_html", [])),
            "image_count": len(c.get("images_base64", [])),
        }
        for c in chunks
    ]
    return answer_text, sources_payload
