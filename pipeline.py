"""Multimodal RAG ingestion & retrieval pipeline for OpenSlate.

Supports two PDF parsing modes (plus DOCX, CSV, and website URLs):
1. Hybrid cloud mode (default on low-RAM hosts):
   - pdfplumber for digital text, reading order, and tables
   - Gemini Vision only for scanned pages or pages with unique images/diagrams
2. Optional local hi_res mode (requires requirements-local.txt):
   - Unstructured.io partition_* + chunk_by_title
"""

from __future__ import annotations

import base64
import csv
import hashlib
import html
import importlib.util
import io
import re
import shutil
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import db
from config import (
    CHROMA_DIR,
    DEFAULT_CHAT_MODEL,
    DEFAULT_COMBINE_UNDER_N_CHARS,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MAX_CHARS,
    DEFAULT_NEW_AFTER_N_CHARS,
    DEFAULT_TOP_K,
    UPLOADS_DIR,
    default_pdf_parser_mode,
    get_google_api_key,
    get_project_chroma_dir,
)

ProgressCallback = Callable[[str, dict[str, Any]], None]

# Shared constants
RETRY_TOKENS = ("429", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED")
MIN_IMAGE_BYTES = 15_000
CSV_ROWS_PER_CHUNK = 40
MAX_URL_TABLES = 10
EMBED_BATCH_SIZE = 40
EMBED_BATCH_PAUSE_S = 28.0
EMBED_QUOTA_WAIT_S = 65.0

HEADING_PATTERN = re.compile(
    r"^(?:\d+(?:\.\d+)*\s+[A-Z]|(?:table|figure|chart|section|chapter|appendix)\b|[IVX]+\.\s+[A-Z])",
    flags=re.IGNORECASE,
)


# ==============================================================================
# 1. Gemini API Helpers
# ==============================================================================

def _require_api_key(api_key: str | None = None) -> str:
    key = (api_key or "").strip() or get_google_api_key()
    if not key:
        raise ValueError(
            "Missing Google Gemini API key. Enter your key in the left sidebar first "
            "(get a free key at https://aistudio.google.com/apikey)."
        )
    return key


def get_gemini_llm(
    model_name: str = DEFAULT_CHAT_MODEL,
    temperature: float = 0,
    api_key: str | None = None,
):
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        google_api_key=_require_api_key(api_key),
        timeout=90,
    )


def get_gemini_embeddings(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    api_key: str | None = None,
):
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(
        model=model_name,
        google_api_key=_require_api_key(api_key),
    )


def validate_gemini_api_key(api_key: str, chat_model: str = DEFAULT_CHAT_MODEL) -> tuple[bool, str]:
    """Check that a user-provided Gemini API key works without saving it anywhere."""
    cleaned = (api_key or "").strip()
    if len(cleaned) < 15:
        return False, "API key looks too short. Paste the full key from Google AI Studio."
    try:
        get_gemini_llm(model_name=chat_model, temperature=0, api_key=cleaned).invoke("Reply with OK")
        return True, "API key verified successfully!"
    except Exception as exc:
        msg = str(exc)
        if any(tok in msg.upper() for tok in ("API_KEY_INVALID", "401", "403", "INVALID")):
            return False, "Invalid or unauthorized API key. Check your key in Google AI Studio."
        return False, f"Could not verify API key: {msg[:180]}"


def extract_response_text(response: Any) -> str:
    """Convert a LangChain Gemini response object into plain text."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            b if isinstance(b, str) else b.get("text", "")
            for b in content
            if isinstance(b, str) or (isinstance(b, dict) and b.get("type") == "text")
        ]
        return "\n".join(parts).strip()
    return str(content)


def invoke_with_retry(llm: Any, messages: list[Any], max_retries: int = 4, base_delay: float = 5.0):
    """Call Gemini with exponential backoff on temporary rate-limit or network errors."""
    for attempt in range(max_retries):
        try:
            return llm.invoke(messages)
        except Exception as exc:
            is_retryable = any(tok in str(exc).upper() for tok in RETRY_TOKENS)
            if attempt < max_retries - 1 and is_retryable:
                time.sleep(base_delay * (2 ** attempt))
            else:
                raise


# ==============================================================================
# 2. Shared Text, Table, URL & Image Helpers
# ==============================================================================

def _split_text(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[str]:
    """Split long text on paragraph boundaries (falling back to lines, then slices)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    current = ""
    for para in re.split(r"\n{2,}", cleaned):
        para = para.strip()
        if not para:
            continue
        if len(para) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            for start in range(0, len(para), max_chars):
                chunks.append(para[start : start + max_chars].strip())
        elif not current:
            current = para
        elif len(current) + len(para) + 2 <= max_chars:
            current = f"{current}\n\n{para}"
        else:
            chunks.append(current)
            current = para
    if current:
        chunks.append(current)
    return chunks


def _rows_to_html_table(rows: list[list[Any]], validate_2d: bool = True) -> tuple[str, str]:
    """Convert table rows into colspan-aware HTML and pipe-separated plain text.

    When validate_2d=True (used for PDF table detection), rejects single-column boxes
    or underlined text frames that only look like tables to layout parsers.
    """
    clean_rows: list[list[str | None]] = []
    for raw_row in rows:
        if not raw_row:
            continue
        row = [None if c is None else re.sub(r"\s+", " ", str(c).strip()) for c in raw_row]
        if any(row):
            clean_rows.append(row)

    if not clean_rows:
        return "", ""

    max_cols = max(len(r) for r in clean_rows)
    if max_cols < 2:
        return "", ""

    if validate_2d:
        if len(clean_rows) == 1:
            # Allow a single-row continuation table only when it has 3+ filled columns
            if sum(1 for c in clean_rows[0] if c) < 3:
                return "", ""
        else:
            filled_rows = sum(1 for r in clean_rows if sum(1 for c in r if c) >= 2)
            if filled_rows < 2 or (filled_rows / len(clean_rows)) < 0.4:
                return "", ""

    html_rows: list[str] = []
    text_lines: list[str] = []
    for r_idx, row in enumerate(clean_rows):
        padded = row + [""] * (max_cols - len(row))
        tag = "th" if r_idx == 0 else "td"
        cells_html: list[str] = []
        cells_text: list[str] = []
        col = 0
        while col < max_cols:
            text_val = padded[col] or ""
            span = 1
            while col + span < max_cols and padded[col + span] is None:
                span += 1
            attr = f' colspan="{span}"' if span > 1 else ""
            cells_html.append(f"<{tag}{attr}>{html.escape(text_val)}</{tag}>")
            if text_val:
                cells_text.append(text_val)
            col += span
        html_rows.append(f"<tr>{''.join(cells_html)}</tr>")
        if cells_text:
            text_lines.append(" | ".join(cells_text))

    thead = f"<thead>{html_rows[0]}</thead>"
    tbody = f"<tbody>{''.join(html_rows[1:])}</tbody>" if len(html_rows) > 1 else ""
    return f"<table>{thead}{tbody}</table>", "\n".join(text_lines)


def _fetch_url_html(url: str, timeout: int = 20) -> str:
    import requests

    headers = {"User-Agent": "Mozilla/5.0 (compatible; OpenSlateRAG/1.0)"}
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def _render_pdf_page_jpeg_b64(pdf_path: Path, page_index: int, max_width: int = 1280) -> str:
    """Render one PDF page to a compact JPEG base64 string using minimal RAM."""
    import pypdfium2 as pdfium

    pdf_doc = pdfium.PdfDocument(str(pdf_path))
    try:
        page = pdf_doc[page_index]
        bitmap = page.render(scale=1.5)
        img = bitmap.to_pil().convert("RGB")
        if img.width > max_width:
            img = img.resize((max_width, max(1, int(img.height * max_width / img.width))))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=78, optimize=True)
        bitmap.close()
        page.close()
        return base64.b64encode(buf.getvalue()).decode("ascii")
    finally:
        pdf_doc.close()


def _transcribe_page_with_gemini(
    image_b64: str,
    page_num: int,
    chat_model: str,
    api_key: str,
) -> tuple[str, list[str]]:
    """Use Gemini Vision to transcribe a visual/scanned PDF page and extract HTML tables."""
    from langchain_core.messages import HumanMessage

    llm = get_gemini_llm(model_name=chat_model, temperature=0, api_key=api_key)
    prompt = (
        f"Extract all content from Page {page_num}. "
        "Transcribe visible text, headings, numbers, and footnotes verbatim. "
        "Convert any tables to valid HTML (<table>...</table>). "
        "Describe charts or diagrams accurately. Return only the extracted content."
    )
    msg = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
        ]
    )
    text_out = extract_response_text(invoke_with_retry(llm, [msg])).strip()
    tables_html = re.findall(r"<table[\s\S]*?</table>", text_out, flags=re.IGNORECASE)
    return text_out, tables_html


# ==============================================================================
# 3. Hybrid PDF Parser (pdfplumber + Title Chunking + Gemini Vision)
# ==============================================================================

def _bbox_contains_word(word: dict[str, Any], bbox: tuple[float, float, float, float]) -> bool:
    cx = (word["x0"] + word["x1"]) * 0.5
    cy = (word["top"] + word["bottom"]) * 0.5
    return (bbox[0] - 2) <= cx <= (bbox[2] + 2) and (bbox[1] - 2) <= cy <= (bbox[3] + 2)


def _find_horizontal_rule_tables(
    page: Any,
    existing_bboxes: list[tuple[float, float, float, float]],
) -> list[dict[str, Any]]:
    """Find borderless tables drawn with 3 horizontal rules (common in academic papers)."""
    pw, ph = float(page.width or 600), float(page.height or 800)
    raw_rules: list[tuple[float, float, float]] = []

    for obj in list(getattr(page, "lines", []) or []) + list(getattr(page, "rects", []) or []):
        h = abs(float(obj.get("bottom", 0)) - float(obj.get("top", 0)))
        x0, x1 = float(obj.get("x0", 0)), float(obj.get("x1", 0))
        y = (float(obj.get("top", 0)) + float(obj.get("bottom", 0))) * 0.5
        if h <= 2.5 and (x1 - x0) >= pw * 0.35 and ph * 0.08 <= y <= ph * 0.92:
            if not any(b[0] - 3 <= (x0 + x1) * 0.5 <= b[2] + 3 and b[1] - 3 <= y <= b[3] + 3 for b in existing_bboxes):
                raw_rules.append((y, x0, x1))

    # Merge line segments sitting on the same y-position
    raw_rules.sort()
    rules: list[tuple[float, float, float]] = []
    for y, x0, x1 in raw_rules:
        if rules and abs(y - rules[-1][0]) <= 2.0:
            py, px0, px1 = rules[-1]
            rules[-1] = (py, min(px0, x0), max(px1, x1))
        else:
            rules.append((y, x0, x1))

    tables: list[dict[str, Any]] = []
    skip_until_y = -1.0
    for i in range(len(rules) - 2):
        y1, x0_1, x1_1 = rules[i]
        y2, x0_2, _ = rules[i + 1]
        y3, x0_3, x1_3 = rules[i + 2]
        if y1 < skip_until_y:
            continue
        aligned = abs(x0_1 - x0_2) <= 25 and abs(x0_2 - x0_3) <= 25 and abs(x1_1 - x1_3) <= 45
        if not (aligned and 8 <= (y2 - y1) <= 55 and 20 <= (y3 - y2) <= 450):
            continue
        bbox = (max(0.0, min(x0_1, x0_2, x0_3) - 2), max(0.0, y1 - 2), min(pw, max(x1_1, x1_3) + 2), min(ph, y3 + 2))
        try:
            rows = page.crop(bbox).extract_table(
                {"vertical_strategy": "text", "horizontal_strategy": "text", "text_x_tolerance": 1.5, "min_words_vertical": 2}
            )
        except Exception:
            rows = None
        if rows:
            t_html, t_text = _rows_to_html_table(rows, validate_2d=True)
            if t_html:
                tables.append({"bbox": bbox, "top": bbox[1], "html": t_html, "text": t_text})
                skip_until_y = y3 + 2
    return tables


def _detect_two_column_gutter(words: list[dict[str, Any]], pw: float, ph: float) -> float | None:
    """Return center x-coordinate of an empty vertical gutter if the page has 2 columns."""
    body = [w for w in words if ph * 0.08 < w["top"] < ph * 0.92]
    if len(body) < 60:
        return None
    lo, hi = int(pw * 0.40), int(pw * 0.60)
    used = [False] * (hi - lo + 1)
    for w in body:
        for x in range(max(lo, int(w["x0"])), min(hi, int(w["x1"])) + 1):
            used[x - lo] = True

    # Find widest empty strip inside the central 20% of the page
    best_start, best_len, cur = -1, 0, -1
    for i, occupied in enumerate(used):
        if not occupied:
            cur = i if cur == -1 else cur
            if (i - cur + 1) > best_len:
                best_start, best_len = cur, i - cur + 1
        else:
            cur = -1

    if best_len < 7:
        return None
    gx = lo + best_start + best_len * 0.5
    left_n = sum(1 for w in body if w["x1"] <= gx)
    right_n = sum(1 for w in body if w["x0"] >= gx)
    return gx if (left_n >= 25 and right_n >= 25) else None


def _group_into_lines(words: list[dict[str, Any]], tol: float, col: int = 0) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    for w in sorted(words, key=lambda w: (round(w["top"], 1), w["x0"])):
        if not lines or abs(w["top"] - lines[-1]["top"]) > tol:
            lines.append({"top": w["top"], "bottom": w["bottom"], "words": [w], "col": col})
        else:
            lines[-1]["words"].append(w)
            lines[-1]["bottom"] = max(lines[-1]["bottom"], w["bottom"])
    return lines


def _is_heading(text: str, words: list[dict[str, Any]], body_size: float) -> bool:
    s = text.strip()
    if len(s) < 3 or len(s) > 150 or s.endswith((",", ";")):
        return False
    total = sum(len(w["text"]) for w in words) or 1
    bold_ratio = sum(
        len(w["text"]) for w in words if any(k in str(w.get("fontname", "")).lower() for k in ("bold", "black", "heavy"))
    ) / total
    avg_size = sum(float(w.get("size", body_size)) for w in words) / len(words)
    return (
        avg_size >= body_size + 1.2
        or (bold_ratio >= 0.6 and not s.endswith("."))
        or bool(HEADING_PATTERN.match(s) and (bold_ratio >= 0.6 or len(s) <= 105))
    )


def _extract_pdf_elements(pdf_path: Path) -> tuple[list[dict[str, Any]], int, int]:
    """Extract ordered title/text/table/vision elements from any PDF using minimal RAM."""
    import pdfplumber
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)

    # Pre-scan page text & large image hashes so repeating logos/watermarks are ignored
    img_counts: Counter[str] = Counter()
    page_info: list[tuple[str, bool, list[str]]] = []
    for pg in reader.pages:
        text = (pg.extract_text() or "").strip()
        imgs = list(getattr(pg, "images", []) or [])
        big_hashes = list({hashlib.md5(im.data).hexdigest() for im in imgs if getattr(im, "data", b"") and len(im.data) >= MIN_IMAGE_BYTES})
        img_counts.update(big_hashes)
        page_info.append((text, bool(imgs), big_hashes))

    repeating_logos = {h for h, cnt in img_counts.items() if total_pages >= 4 and cnt >= 3}

    # Pass 1: Read tables and visual lines per page; track repeating margin headers/footers
    margin_counts: Counter[str] = Counter()
    pages_data: list[dict[str, Any]] = []
    table_total = 0
    vision_total = 0

    with pdfplumber.open(str(pdf_path)) as pdf:
        for idx, page in enumerate(pdf.pages):
            pnum = idx + 1
            pw, ph = float(page.width or 600), float(page.height or 800)
            pypdf_text, has_any_img, big_hashes = page_info[idx]
            has_unique_img = any(h not in repeating_logos for h in big_hashes)

            if len(pypdf_text) < 40 or (len(pypdf_text) < 150 and has_any_img) or has_unique_img:
                pages_data.append({"vision": True, "page": pnum, "idx": idx, "text": pypdf_text})
                vision_total += 1
                continue

            # Bordered tables first, then borderless horizontal-rule tables
            tables: list[dict[str, Any]] = []
            bboxes: list[tuple[float, float, float, float]] = []
            for t in page.find_tables() or []:
                tb = t.bbox
                if tb[3] < ph * 0.08 or tb[1] > ph * 0.92:
                    continue
                t_html, t_text = _rows_to_html_table(t.extract() or [], validate_2d=True)
                if t_html:
                    bboxes.append(tb)
                    tables.append({"top": tb[1], "kind": "table", "text": t_text, "html": t_html})
            for bt in _find_horizontal_rule_tables(page, bboxes):
                bboxes.append(bt["bbox"])
                tables.append({"top": bt["top"], "kind": "table", "text": bt["text"], "html": bt["html"]})
            table_total += len(tables)

            # Extract words outside table regions (x_tolerance=1.5 fixes tight-kerning PDFs)
            all_words = page.extract_words(x_tolerance=1.5, y_tolerance=3.0, extra_attrs=["fontname", "size"]) or []
            words = [w for w in all_words if not any(_bbox_contains_word(w, b) for b in bboxes)]
            sizes = [float(w.get("size", 10)) for w in words if w.get("text", "").strip()]
            body_size = sorted(sizes)[len(sizes) // 2] if sizes else 10.0
            line_tol = max(2.5, body_size * 0.42)

            gutter = _detect_two_column_gutter(words, pw, ph)
            if gutter is not None:
                span = [w for w in words if w["x0"] < gutter < w["x1"]]
                left = [w for w in words if w["x1"] <= gutter]
                right = [w for w in words if w["x0"] >= gutter]
                lines = (
                    _group_into_lines(span, line_tol, 0)
                    + _group_into_lines(left, line_tol, 1)
                    + _group_into_lines(right, line_tol, 2)
                )
            else:
                lines = _group_into_lines(words, line_tol, 0)

            seen_margin: set[str] = set()
            prepared: list[dict[str, Any]] = []
            for ln in lines:
                lwords = sorted(ln["words"], key=lambda w: w["x0"])
                text = " ".join(w["text"] for w in lwords).strip()
                if not text:
                    continue
                in_margin = ln["top"] < ph * 0.09 or ln["bottom"] > ph * 0.93
                norm = re.sub(r"\d+", "#", text.lower())
                if in_margin:
                    seen_margin.add(norm)
                prepared.append({"top": ln["top"], "col": ln["col"], "words": lwords, "text": text, "margin": in_margin, "norm": norm})
            margin_counts.update(seen_margin)
            pages_data.append({"vision": False, "page": pnum, "ph": ph, "body_size": body_size, "lines": prepared, "tables": tables})

    # Any top/bottom margin line repeated across multiple pages is a running header/footer
    min_rep = 3 if total_pages >= 6 else max(2, total_pages // 2)
    repeating_headers = {n for n, c in margin_counts.items() if total_pages >= 3 and c >= min_rep}

    # Pass 2: Build clean reading-order elements
    elements: list[dict[str, Any]] = []
    for pd in pages_data:
        pnum = pd["page"]
        if pd["vision"]:
            elements.append({"kind": "vision", "page": pnum, "idx": pd["idx"], "text": pd["text"], "html": ""})
            continue

        body_size = pd["body_size"]
        text_items: list[dict[str, Any]] = []
        for ln in pd["lines"]:
            t = ln["text"]
            is_pg_num = bool(re.match(r"^(?:\d{1,4}|page\s+\d+(?:\s*(?:of|/)\s*\d+)?)$", t, flags=re.IGNORECASE))
            if ln["margin"] and (is_pg_num or ln["norm"] in repeating_headers):
                continue
            kind = "title" if _is_heading(t, ln["words"], body_size) else "text"
            text_items.append({"top": ln["top"], "col": ln["col"], "kind": kind, "text": t, "html": ""})

        # Keep column reading order on 2-column pages
        if any(it["col"] in (1, 2) for it in text_items):
            top_tbl = [tb for tb in pd["tables"] if tb["top"] < pd["ph"] * 0.5]
            bot_tbl = [tb for tb in pd["tables"] if tb["top"] >= pd["ph"] * 0.5]
            stream = (
                sorted([it for it in text_items if it["col"] == 0] + top_tbl, key=lambda x: x["top"])
                + sorted([it for it in text_items if it["col"] == 1], key=lambda x: x["top"])
                + sorted([it for it in text_items if it["col"] == 2], key=lambda x: x["top"])
                + sorted(bot_tbl, key=lambda x: x["top"])
            )
        else:
            stream = sorted(text_items + pd["tables"], key=lambda x: x["top"])

        para_gap = max(12.0, body_size * 1.55)
        buf: list[str] = []
        last_top: float | None = None
        last_col: int | None = None

        def flush_buf() -> None:
            nonlocal buf, last_top, last_col
            if buf:
                elements.append({"kind": "text", "page": pnum, "text": " ".join(buf), "html": ""})
                buf, last_top, last_col = [], None, None

        for it in stream:
            if it["kind"] in ("table", "title"):
                flush_buf()
                elements.append({"kind": it["kind"], "page": pnum, "text": it["text"], "html": it["html"]})
            else:
                col = it.get("col", 0)
                if (last_col is not None and col != last_col) or (last_top is not None and it["top"] - last_top > para_gap):
                    flush_buf()
                buf.append(it["text"])
                last_top, last_col = it["top"], col
        flush_buf()

    return elements, table_total, vision_total


def _chunk_by_title(
    elements: list[dict[str, Any]],
    max_chars: int = DEFAULT_MAX_CHARS,
    new_after: int = DEFAULT_NEW_AFTER_N_CHARS,
    combine_under: int = DEFAULT_COMBINE_UNDER_N_CHARS,
) -> list[dict[str, Any]]:
    """Group elements under their section heading without ever splitting a table in half."""
    chunks: list[dict[str, Any]] = []
    texts: list[str] = []
    tables: list[str] = []
    page: int | None = None
    size = 0

    def flush() -> None:
        nonlocal texts, tables, page, size
        if texts or tables:
            chunks.append({
                "page_number": page,
                "text": "\n\n".join(texts).strip(),
                "tables": list(tables),
                "needs_vision": False,
                "types": ["text", "table"] if tables else ["text"],
            })
        texts, tables, page, size = [], [], None, 0

    for el in elements:
        kind, txt, t_html, pg = el["kind"], el["text"].strip(), el["html"], el["page"]

        if kind == "vision":
            flush()
            chunks.append({"page_number": pg, "page_index": el["idx"], "text": txt, "tables": [], "needs_vision": True, "types": ["text", "image"]})
            continue
        if not txt and not t_html:
            continue

        if kind == "title":
            if size >= combine_under or tables:
                flush()
        elif kind == "table":
            if tables or (page is not None and page != pg) or (size > 600 and size + len(txt) > max_chars):
                flush()
        elif len(txt) > max_chars:
            flush()
            for piece in _split_text(txt, max_chars):
                chunks.append({"page_number": pg, "text": piece, "tables": [], "needs_vision": False, "types": ["text"]})
            continue
        elif size > 0 and (size + len(txt) > max_chars or (size >= new_after and len(txt) >= 120)):
            flush()

        page = pg if page is None else page
        if txt:
            texts.append(txt)
            size += len(txt) + 2
        if t_html:
            tables.append(t_html)
            if size >= new_after:
                flush()
    flush()

    # Merge tiny trailing text-only chunks back into the previous text chunk when safe
    merged: list[dict[str, Any]] = []
    for ch in chunks:
        if (
            merged
            and not ch["needs_vision"] and not merged[-1]["needs_vision"]
            and not ch["tables"] and not merged[-1]["tables"]
            and len(ch["text"]) < combine_under
            and len(merged[-1]["text"]) + len(ch["text"]) + 2 <= max_chars
        ):
            merged[-1]["text"] = f"{merged[-1]['text']}\n\n{ch['text']}".strip()
        else:
            merged.append(ch)
    return merged


# ==============================================================================
# 4. Lightweight Non-PDF Parsers (DOCX, CSV, URL)
# ==============================================================================

def _extract_non_pdf_items(stype: str, src: str, max_chars: int) -> tuple[list[dict[str, Any]], str]:
    path = Path(src)
    items: list[dict[str, Any]] = []

    if stype == "docx":
        import docx

        d = docx.Document(str(path))
        paragraphs = [p.text.strip() for p in d.paragraphs if p.text.strip()]
        for piece in _split_text("\n\n".join(paragraphs), max_chars):
            items.append({"page_number": 1, "text": piece, "tables": [], "needs_vision": False, "types": ["text"]})
        for tbl in d.tables:
            t_html, t_text = _rows_to_html_table([[c.text.strip() for c in r.cells] for r in tbl.rows], validate_2d=False)
            if t_html:
                items.append({"page_number": 1, "text": t_text, "tables": [t_html], "needs_vision": False, "types": ["text", "table"]})
        return items, f"Extracted {len(paragraphs)} paragraphs & {len(d.tables)} tables"

    if stype == "csv":
        with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
            rows = list(csv.reader(f))
        if not rows:
            raise ValueError("CSV file is empty.")
        header, data = rows[0], rows[1:]
        for start in range(0, max(1, len(data)), CSV_ROWS_PER_CHUNK):
            batch = [header] + data[start : start + CSV_ROWS_PER_CHUNK]
            t_html, t_text = _rows_to_html_table(batch, validate_2d=False)
            items.append({"page_number": 1, "text": t_text, "tables": [t_html] if t_html else [], "needs_vision": False, "types": ["text", "table"]})
        return items, f"Parsed {len(data)} CSV rows into {len(items)} table chunk(s)"

    if stype == "url":
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(_fetch_url_html(src), "html.parser")
        for tag in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
            tag.decompose()
        tables = [str(t) for t in soup.find_all("table")[:MAX_URL_TABLES]]
        text = soup.get_text(separator="\n", strip=True)
        if not text:
            raise ValueError("No readable text found at this URL.")
        for piece in _split_text(text, max_chars):
            items.append({"page_number": 1, "text": piece, "tables": [], "needs_vision": False, "types": ["text"]})
        for t_html in tables:
            items.append({"page_number": 1, "text": re.sub("<[^>]+>", " ", t_html)[:max_chars], "tables": [t_html], "needs_vision": False, "types": ["text", "table"]})
        return items, f"Extracted {len(text.splitlines())} lines & {len(tables)} tables from webpage"

    raise ValueError(f"Unsupported source type: {stype}")


# ==============================================================================
# 5. Optional Local Unstructured hi_res Path
# ==============================================================================

def _has_unstructured() -> bool:
    return importlib.util.find_spec("unstructured") is not None


def _run_unstructured_parse(stype: str, src: str, settings: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    """Partition and chunk using local Unstructured.io libraries (high-RAM mode)."""
    from unstructured.chunking.title import chunk_by_title

    if stype == "pdf":
        from unstructured.partition.pdf import partition_pdf

        try:
            elements = partition_pdf(
                filename=src,
                strategy="hi_res",
                infer_table_structure=True,
                extract_image_block_types=["Image"],
                extract_image_block_to_payload=True,
            )
        except Exception:
            elements = partition_pdf(filename=src, strategy="fast")
    elif stype == "docx":
        from unstructured.partition.docx import partition_docx

        elements = partition_docx(filename=src, infer_table_structure=True)
    elif stype == "csv":
        from unstructured.partition.csv import partition_csv

        elements = partition_csv(filename=src)
    elif stype == "url":
        from unstructured.partition.html import partition_html

        elements = partition_html(text=_fetch_url_html(src), skip_headers_and_footers=True)
    else:
        raise ValueError(f"Unsupported source type: {stype}")

    raw_chunks = chunk_by_title(
        elements,
        max_characters=int(settings.get("max_characters", DEFAULT_MAX_CHARS)),
        new_after_n_chars=int(settings.get("new_after_n_chars", DEFAULT_NEW_AFTER_N_CHARS)),
        combine_text_under_n_chars=int(settings.get("combine_text_under_n_chars", DEFAULT_COMBINE_UNDER_N_CHARS)),
    )

    items: list[dict[str, Any]] = []
    for ch in raw_chunks:
        meta = getattr(ch, "metadata", None)
        page_num = getattr(meta, "page_number", None) if meta else None
        tables: list[str] = []
        images: list[str] = []
        for el in (getattr(meta, "orig_elements", None) or []) if meta else []:
            em = getattr(el, "metadata", None)
            if page_num is None and em:
                page_num = getattr(em, "page_number", None)
            if type(el).__name__ == "Table":
                tables.append(getattr(em, "text_as_html", None) or getattr(el, "text", ""))
            elif type(el).__name__ == "Image" and getattr(em, "image_base64", None):
                images.append(em.image_base64)
        types = ["text"] + (["table"] if tables else []) + (["image"] if images else [])
        items.append({
            "page_number": page_num,
            "text": getattr(ch, "text", str(ch)),
            "tables": [t for t in tables if t],
            "images": images,
            "needs_vision": False,
            "types": types,
        })
    return items, len(elements)


# ==============================================================================
# 6. AI Summarisation & Vector Store (ChromaDB)
# ==============================================================================

def create_ai_enhanced_summary(
    text: str,
    tables: list[str],
    images: list[str],
    chat_model: str = DEFAULT_CHAT_MODEL,
    api_key: str | None = None,
) -> str:
    """Create a rich, searchable description for chunks containing tables or images."""
    from langchain_core.messages import HumanMessage

    try:
        llm = get_gemini_llm(model_name=chat_model, temperature=0, api_key=api_key)
        table_block = "".join(f"\nTable {i + 1}:\n{t}\n" for i, t in enumerate(tables))
        prompt = (
            "Write a detailed, searchable summary for document retrieval covering "
            "key facts, numbers, topics, questions answered, and visual/table details.\n\n"
            f"TEXT:\n{text}\n{table_block}\nSUMMARY:"
        )
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for b64 in images:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        return extract_response_text(invoke_with_retry(llm, [HumanMessage(content=content)]))
    except Exception:
        fallback = f"{text[:300]}..." if len(text) > 300 else text
        return f"{fallback} [Tables: {len(tables)}, Images: {len(images)}]"


def get_vector_store(project_id: str, embedding_model: str = DEFAULT_EMBEDDING_MODEL, api_key: str | None = None):
    from langchain_chroma import Chroma

    return Chroma(
        collection_name=f"project_{project_id.replace('-', '_')}",
        embedding_function=get_gemini_embeddings(model_name=embedding_model, api_key=api_key),
        persist_directory=str(get_project_chroma_dir(project_id)),
        collection_metadata={"hnsw:space": "cosine"},
    )


def delete_document_vectors(
    project_id: str,
    document_id: str,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    api_key: str | None = None,
) -> None:
    try:
        persist_dir = get_project_chroma_dir(project_id)
        if any(persist_dir.iterdir()):
            get_vector_store(project_id, embedding_model=embedding_model, api_key=api_key).delete(
                where={"document_id": document_id}
            )
    except Exception:
        pass


def delete_project_storage(project_id: str) -> None:
    for folder in (UPLOADS_DIR / project_id, CHROMA_DIR / f"project_{project_id}"):
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)


def _embed_and_store_batches(
    project_id: str,
    document_id: str,
    doc_name: str,
    chunks: list[dict[str, Any]],
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    on_batch: Callable[[int, int], None] | None = None,
    api_key: str | None = None,
) -> int:
    """Embed chunks in paced batches to respect Gemini free-tier rate limits."""
    from langchain_core.documents import Document

    delete_document_vectors(project_id, document_id, embedding_model=embedding_model, api_key=api_key)
    store = get_vector_store(project_id, embedding_model=embedding_model, api_key=api_key)
    total = len(chunks)

    for start in range(0, total, EMBED_BATCH_SIZE):
        batch = chunks[start : start + EMBED_BATCH_SIZE]
        docs = [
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
                store.add_documents(documents=docs, ids=ids)
                break
            except Exception as exc:
                err = str(exc).upper()
                if attempt < 4 and any(tok in err for tok in RETRY_TOKENS):
                    wait_s = EMBED_QUOTA_WAIT_S if ("MINUTE" in err or "RESOURCE_EXHAUSTED" in err) else 10.0 * (2 ** attempt)
                    if on_batch:
                        on_batch(start, total)
                    time.sleep(wait_s)
                else:
                    raise

        done = min(start + EMBED_BATCH_SIZE, total)
        if on_batch:
            on_batch(done, total)
        if done < total:
            time.sleep(EMBED_BATCH_PAUSE_S)

    return total


def vectorize_saved_chunks(
    document_id: str,
    on_progress: ProgressCallback | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Retry only embedding/ChromaDB storage using chunks already saved in SQLite."""
    resolved_key = _require_api_key(api_key)
    doc = db.get_document(document_id)
    if not doc:
        raise ValueError(f"Document {document_id} not found.")
    project = db.get_project(doc["project_id"])
    chunks = db.list_chunks(document_id)
    if not project or not chunks:
        raise ValueError("No saved chunks found. Run the full pipeline first.")

    emb_model = project["settings"].get("embedding_model", DEFAULT_EMBEDDING_MODEL)
    steps = dict(doc.get("step_states") or {})

    def emit(status: str, message: str, err: str = "") -> None:
        steps["vectorization"] = {"status": status, "message": message}
        doc_status = "ready" if status == "completed" else ("failed" if status == "failed" else "processing")
        db.update_document_progress(document_id, status=doc_status, current_step="vectorization", step_states=steps, error_message=err)
        if on_progress:
            on_progress("vectorization", {"status": status, "message": message})

    try:
        emit("in_progress", f"Embedding {len(chunks)} chunks with {emb_model}...")
        _embed_and_store_batches(
            project_id=project["id"],
            document_id=document_id,
            doc_name=doc["name"],
            chunks=chunks,
            embedding_model=emb_model,
            on_batch=lambda d, t: emit("in_progress", f"Embedded {d}/{t} chunks..."),
            api_key=resolved_key,
        )
        emit("completed", f"Stored {len(chunks)} embedded chunks in ChromaDB")
        return db.get_document(document_id) or doc
    except Exception as exc:
        emit("failed", str(exc), err=str(exc))
        raise


# ==============================================================================
# 7. Public Pipeline Entrypoints
# ==============================================================================

def ingest_document(
    document_id: str,
    on_progress: ProgressCallback | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Run the full multimodal RAG ingestion pipeline for a queued document."""
    resolved_key = _require_api_key(api_key)
    doc = db.get_document(document_id)
    if not doc:
        raise ValueError(f"Document {document_id} not found.")
    project = db.get_project(doc["project_id"])
    if not project:
        raise ValueError(f"Project {doc['project_id']} not found.")

    settings = project["settings"]
    stype = doc["source_type"].lower()
    src = doc["source_location"]
    max_chars = int(settings.get("max_characters", DEFAULT_MAX_CHARS))
    new_after = int(settings.get("new_after_n_chars", DEFAULT_NEW_AFTER_N_CHARS))
    combine_under = int(settings.get("combine_text_under_n_chars", DEFAULT_COMBINE_UNDER_N_CHARS))
    chat_model = settings.get("chat_model", DEFAULT_CHAT_MODEL)
    emb_model = settings.get("embedding_model", DEFAULT_EMBEDDING_MODEL)
    delay = float(settings.get("request_delay_seconds", 1.5))
    parser_mode = settings.get("pdf_parser_mode", default_pdf_parser_mode())

    steps = dict(doc.get("step_states") or {})
    steps.setdefault("upload", {"status": "completed", "message": "Completed"})
    steps.setdefault("queued", {"status": "completed", "message": "Completed"})

    def emit(step: str, status: str, message: str, **extra: Any) -> None:
        steps[step] = {"status": status, "message": message}
        doc_status = "failed" if status == "failed" else ("ready" if step == "vectorization" and status == "completed" else "processing")
        db.update_document_progress(document_id, status=doc_status, current_step=step, step_states=steps, **extra)
        if on_progress:
            on_progress(step, {"status": status, "message": message, **extra})

    try:
        # Step 1 & 2: Parse into elements and group into semantic chunks
        emit("partitioning", "in_progress", f"Extracting elements from {stype.upper()}...")
        use_hi_res = parser_mode == "hi_res" and _has_unstructured()

        if use_hi_res:
            try:
                raw_items, el_count = _run_unstructured_parse(stype, src, settings)
                part_msg = f"Extracted {el_count} elements (Unstructured hi_res)"
            except (ImportError, MemoryError):
                use_hi_res = False

        if not use_hi_res:
            if stype == "pdf":
                elements, tbl_n, vis_n = _extract_pdf_elements(Path(src))
                el_count = len(elements)
                part_msg = f"Extracted {el_count} elements ({tbl_n} tables, {vis_n} visual/scanned pages)"
                raw_items = _chunk_by_title(elements, max_chars=max_chars, new_after=new_after, combine_under=combine_under)
            else:
                raw_items, part_msg = _extract_non_pdf_items(stype, src, max_chars=max_chars)
                el_count = len(raw_items)

        if not raw_items:
            raise ValueError("No readable content was extracted from this source.")

        emit("partitioning", "completed", part_msg, element_count=el_count)
        emit("chunking", "completed", f"Created {len(raw_items)} chunks (max {max_chars} chars)", chunk_count=len(raw_items), summarised_count=0)

        # Step 3: Enrich visual/table chunks with Gemini Vision OCR & searchable summaries
        processed: list[dict[str, Any]] = []
        total = len(raw_items)
        ai_count = 0

        for idx, item in enumerate(raw_items):
            num = idx + 1
            tables = list(item.get("tables") or [])
            images = list(item.get("images") or [])
            text = item.get("text", "")
            types = list(item.get("types") or ["text"])
            has_ai = False
            enhanced = text

            if item.get("needs_vision"):
                emit("summarisation", "in_progress", f"Chunk {num}/{total}: Gemini Vision on Page {item['page_number']}...", summarised_count=idx)
                try:
                    img_b64 = _render_pdf_page_jpeg_b64(Path(src), item["page_index"])
                    v_text, v_tables = _transcribe_page_with_gemini(img_b64, item["page_number"], chat_model, resolved_key)
                    images = [img_b64]
                    tables = v_tables
                    types = ["text", "image"] + (["table"] if v_tables else [])
                    text = f"{text}\n\n{v_text}".strip() if text else v_text
                    enhanced = v_text or text
                    has_ai = True
                    ai_count += 1
                    if delay > 0:
                        time.sleep(delay)
                except Exception as exc:
                    text = text or f"[Page {item['page_number']} vision OCR failed: {exc}]"
                    enhanced = text
                    types = ["text"]
            elif tables or images:
                emit("summarisation", "in_progress", f"Chunk {num}/{total}: creating AI summary...", summarised_count=idx)
                enhanced = create_ai_enhanced_summary(text, tables, images, chat_model=chat_model, api_key=resolved_key)
                has_ai = True
                ai_count += 1
                if delay > 0:
                    time.sleep(delay)
            else:
                emit("summarisation", "in_progress", f"Chunk {num}/{total}: text chunk", summarised_count=idx)

            processed.append({
                "id": str(uuid.uuid4()),
                "chunk_index": idx,
                "page_number": item.get("page_number"),
                "types": types,
                "enhanced_content": enhanced,
                "raw_text": text,
                "tables_html": tables,
                "images_base64": images,
                "has_ai_summary": has_ai,
            })
            db.update_document_progress(document_id, summarised_count=num)

        emit("summarisation", "completed", f"Processed {total}/{total} chunks ({ai_count} AI-enhanced)", summarised_count=total)

        # Step 4: Save full multimodal chunks in SQLite and vectors in ChromaDB
        db.replace_document_chunks(document_id, project["id"], processed)
        emit("vectorization", "in_progress", f"Embedding {len(processed)} chunks with {emb_model}...")
        _embed_and_store_batches(
            project_id=project["id"],
            document_id=document_id,
            doc_name=doc["name"],
            chunks=processed,
            embedding_model=emb_model,
            on_batch=lambda d, t: emit("vectorization", "in_progress", f"Embedded {d}/{t} chunks..."),
            api_key=resolved_key,
        )
        emit("vectorization", "completed", f"Stored {len(processed)} chunks in ChromaDB", error_message="")
        return db.get_document(document_id) or doc

    except Exception as exc:
        latest = db.get_document(document_id)
        emit(latest["current_step"] if latest else "partitioning", "failed", str(exc), error_message=str(exc))
        raise


def answer_question(
    project_id: str,
    query: str,
    chat_history: list[dict[str, Any]] | None = None,
    api_key: str | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Retrieve top-k chunks from ChromaDB, load raw content from SQLite, and answer via Gemini."""
    from langchain_core.messages import HumanMessage

    resolved_key = _require_api_key(api_key)
    project = db.get_project(project_id)
    if not project:
        raise ValueError("Project not found.")

    if not any(d["status"] == "ready" for d in db.list_documents(project_id)):
        return "No processed documents are available in this project yet. Upload a file or add a URL first.", []

    settings = project["settings"]
    store = get_vector_store(project_id, embedding_model=settings.get("embedding_model", DEFAULT_EMBEDDING_MODEL), api_key=resolved_key)
    results = store.similarity_search(query, k=int(settings.get("top_k", DEFAULT_TOP_K)))
    chunks = db.get_chunks_by_ids([r.metadata["chunk_id"] for r in results if r.metadata.get("chunk_id")])

    if not chunks:
        return "I don't have enough information to answer that question based on the provided documents.", []

    history_block = ""
    if chat_history:
        lines = [f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content'][:500]}" for m in chat_history[-6:]]
        history_block = "RECENT CONVERSATION:\n" + "\n".join(lines) + "\n\n"

    doc_blocks: list[str] = []
    images_b64: list[str] = []
    for i, c in enumerate(chunks, start=1):
        pg = f"Page {c['page_number']}" if c.get("page_number") else "N/A"
        block = f"--- Document {i} ({c.get('document_name', 'Source')}, {pg}) ---\n"
        if c["raw_text"]:
            block += f"TEXT:\n{c['raw_text']}\n\n"
        for j, t_html in enumerate(c.get("tables_html", []), start=1):
            block += f"TABLE {j}:\n{t_html}\n\n"
        doc_blocks.append(block)
        images_b64.extend(c.get("images_base64", []))

    prompt = (
        f"{history_block}Answer this question using only the documents below: {query}\n\n"
        f"{''.join(doc_blocks)}"
        "Cross-check HTML tables against accompanying TEXT before deciding a value is missing. "
        "Cite document names and page numbers. If the documents do not contain enough information, "
        'reply: "I don\'t have enough information to answer that question based on the provided documents."'
    )

    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    content.extend({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}} for b in images_b64)

    llm = get_gemini_llm(model_name=settings.get("chat_model", DEFAULT_CHAT_MODEL), temperature=0, api_key=resolved_key)
    answer_text = extract_response_text(invoke_with_retry(llm, [HumanMessage(content=content)]))

    sources = [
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
    return answer_text, sources
