# ◈ OpenSlate — Multimodal RAG

[![Streamlit App](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://openslate-multimodal-rag.streamlit.app/)
[![Version](https://img.shields.io/badge/Current%20Release-v3%20Hybrid%20pdfplumber-7C3AED)](https://openslate-multimodal-rag.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Google Gemini](https://img.shields.io/badge/AI-Google%20Gemini-4285F4?logo=google&logoColor=white)](https://aistudio.google.com/)
[![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-orange)](https://www.trychroma.com/)

A dark-mode, responsive **Multimodal Retrieval-Augmented Generation (RAG)** web app built with **Streamlit**, **Google Gemini**, **LangChain**, **`pdfplumber`**, and **ChromaDB**. Upload **PDFs (including bordered digital tables & scanned pages)**, **DOCX**, **CSV**, or **Website URLs**, inspect every extracted chunk, HTML table, image, and AI summary, and chat with inline source citations.

🚀 **Live App:** **https://openslate-multimodal-rag.streamlit.app/**

---

## 🏗️ Current Architecture & Workflow (v3 — Live)

![OpenSlate v3 Multimodal RAG Architecture](assets/v3_architecture.jpg)

```mermaid
flowchart LR
    A["PDF · DOCX · CSV · URL<br/>(app.py | max 50 MB)"] --> B["Hybrid Parser<br/>pdfplumber + pypdf + pypdfium2"]
    B --> C["Step 1: Element Extraction<br/>Title/Text · colspan HTML Tables · Vision Pages"]
    C --> D["Step 2: Title-Based Chunking<br/>max=3000 · new=2400 · combine=500"]
    D --> E1["Text Chunks<br/>(pass-through)"]
    D --> E2["Table / Vision Chunks<br/>Gemini Vision OCR & AI Summaries"]
    E1 --> F["Step 4: Dual Storage<br/>ChromaDB (embeddings) + SQLite (raw/HTML/b64)"]
    E2 --> F
    Q["User Query<br/>(+ last 6 msgs, BYOK key)"] --> S["Step 5: Similarity Search<br/>ChromaDB (top_k = 5)"]
    F -.-> S
    S --> H["Step 6: Hydrate Raw Chunks<br/>SQLite (text + HTML + images)"]
    H --> G["Step 7: Gemini Answer<br/>Cross-checks HTML vs raw text"]
    Q -.-> G
    G --> O["Grounded Answer + Citations"]
```

---

## 📊 Version Evolution & Comparison (`v1 → v2 → v3`)

![OpenSlate v1 vs v2 vs v3 Quantitative Comparison](assets/version_comparison_charts.png)

![OpenSlate Architecture Evolution Matrix](assets/version_evolution_matrix.png)

*Benchmarks measured on the 55-page `UGC_Regulations_2018.pdf` (`19` digital bordered tables + `2` scanned/image pages on p.46–47):*
- **v1 (`Unstructured.io hi_res`):** Strong local ML parsing (`162` chunks, `24` table chunks), but ~2.5 GB+ RAM + Poppler/Tesseract crashed free Streamlit Cloud, and Unstructured HTML dropped `800 metres` on Page 13.
- **v2 (`pypdf` + Gemini Vision + BYOK):** Fixed cloud RAM (`~120 MB`) and added per-session BYOK + `owner_id` isolation, but only routed scanned/image pages — missing all **19** digital bordered PDF tables.
- **v3 (`Hybrid pdfplumber` + Title Chunking + Vision — Current Live):** Combines the strengths of both — detects **all 19 bordered tables** as `colspan`-aware HTML (`800 metres` intact!), creates **153 title-based chunks** (`132` text, `19` table, `2` echo-free Vision pages) with **21 AI summaries** in **~9.2 s**, while staying in **~150 MB RAM** on free Streamlit Cloud.

---

## ✨ Features

- **Bring Your Own Key (BYOK) & Session Privacy**
  - Every visitor connects their own **Google Gemini API key** directly in the main menu (left sidebar) or mobile-friendly welcome screen.
  - Keys are verified live (`validate_gemini_api_key()`), stored **strictly in the current browser session** (`st.session_state`), and never written to disk or shared across visitors.
  - Each browser session gets an **isolated workspace** (`owner_id` scoping in SQLite), so users cannot see each other's projects, documents, or chats.
- **Projects Dashboard**
  - Create, search, open, and safely delete projects (with a confirmation modal) in responsive **Grid** or **List** layouts.
- **Multi-Source Knowledge Base**
  - **PDF** (up to 50 MB) — universal, document-agnostic parsing: bordered digital tables (`pdfplumber` → `colspan` HTML), borderless academic (`booktabs`) horizontal-rule tables, automatic 2-column reading order, repeating header/footer & logo/watermark auto-skipping, semantic headings, and scanned/unique-image pages (Gemini Vision OCR).
  - **DOCX** — extracts paragraphs and structured HTML tables (`python-docx`).
  - **CSV** — splits rows into structured HTML table batches (40 rows/chunk).
  - **Website URLs** — fetches and parses clean webpage text and tables via `requests` + `BeautifulSoup`.
- **Dual PDF Parsing Modes** *(configurable per project in **Settings → PDF parser mode**)*
  - **Hybrid `pdfplumber` + Gemini Vision (Cloud — default on Streamlit Cloud):** ~150 MB RAM, zero PyTorch, zero system binaries. Combines bordered & `booktabs` table detection with 2D validation, repeating header/footer & watermark MD5 filtering, 2-column gutter detection, pure-Python title-based chunking, and Gemini Vision for scanned/visual pages.
  - **Unstructured `hi_res` (Local / High-RAM):** Uses `unstructured[all-docs]` + `unstructured-inference` with Poppler & Tesseract OCR. Automatically falls back to Hybrid mode if unavailable or out of memory.
- **Processing Pipeline Modal & Chunk Inspector**
  - Live step-by-step progress: `Save File` → `Queued` → `Partitioning` → `Chunking` → `Summarisation` → `Vectorization & Storage` → `View Chunks`.
  - Filter chunks by **All / Text / Image / Table**, search content, and inspect raw text, Markdown-rendered **AI Summaries**, formatted **HTML Tables**, and extracted **Images**.
  - Rate-limit-safe batched embeddings (`40` chunks/batch, `28 s` pacing, `65 s` retry on `429`) plus a **⚡ Retry Vectorization** button to resume embeddings without re-parsing.
- **Multimodal Chat with Citations**
  - Multi-turn conversational Q&A (carries last 6 messages), automatic chat titling, and collapsible **Sources & Retrieved Chunks** showing page numbers, content badges, and previews.
  - `top_k = 5` retrieval with a prompt that cross-checks extracted HTML tables against raw chunk text for high accuracy on multi-page tables.
- **Responsive Dark-Mode UI**
  - Styled for desktop, laptop (`≤1280px`), tablet (`≤1024px`), and mobile (`≤768px`) viewports.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend / App Server | Streamlit (custom dark-mode CSS, responsive breakpoints) |
| LLM & Vision | Google Gemini (`gemini-3.5-flash-lite` by default, configurable) |
| Embeddings | Google Gemini Embeddings (`gemini-embedding-001`, 3072-dim) |
| Vector Store | ChromaDB (per-project cosine HNSW collection, local persistence) |
| Metadata & Chunk DB | SQLite (`data/openslate.db`) with `owner_id` isolation & cascade deletes |
| Cloud Hybrid Parsing (v3 Default) | `pdfplumber` (60 KB wheel), `pypdf`, `pypdfium2`, `Pillow`, `python-docx`, `BeautifulSoup`, `requests`, Gemini Vision |
| Local `hi_res` Parsing (Optional) | `unstructured[all-docs]`, `unstructured-inference`, Poppler, Tesseract OCR |

---

## 📁 Project Structure

```text
openslate-multimodal-rag/
├── app.py                   # Streamlit UI, BYOK gate, modals, routing, and chat view
├── config.py                # Paths, defaults, cloud detection, session key & mask helpers
├── db.py                    # SQLite persistence & owner_id session isolation
├── pipeline.py              # v3 Hybrid pdfplumber + Gemini Vision & v1 Unstructured hi_res pipelines
├── styles.py                # Custom dark-mode & responsive CSS theme
├── assets/                  # Architecture diagram & v1/v2/v3 comparison charts
│   ├── v3_architecture.jpg
│   ├── version_comparison_charts.png
│   └── version_evolution_matrix.png
├── requirements.txt         # Lightweight cloud dependencies (Streamlit Community Cloud)
├── requirements-local.txt   # Optional heavy extras for Unstructured hi_res mode
├── packages.txt             # System packages for Streamlit Cloud
├── Dockerfile               # Container config (non-root UID 1000, port 8501)
├── .dockerignore
├── .env.example             # Optional local environment template
└── .gitignore               # Excludes .env, data/, .venv/, __pycache__/
```

---

## 💻 Local Setup

### 1. Clone the repository
```bash
git clone https://github.com/dabbyyogesh/openslate-multimodal-rag.git
cd openslate-multimodal-rag
```

### 2. Create a virtual environment & install dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # On macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

#### Optional: Enable local Unstructured `hi_res` mode
1. Install system dependencies:
   - **Windows (PowerShell):**
     ```powershell
     winget install oschwartz10612.Poppler
     winget install UB-Mannheim.TesseractOCR
     ```
   - **Ubuntu/Debian:** `sudo apt-get install poppler-utils tesseract-ocr libmagic1 libgl1 libglib2.0-0`
2. Install heavy extras:
   ```powershell
   pip install -r requirements-local.txt
   ```

### 3. Run the app
```powershell
streamlit run app.py
```
Open **http://localhost:8501**, paste your free API key from [Google AI Studio](https://aistudio.google.com/apikey) into the main menu (or welcome card), click **Verify & Connect Key**, and start creating projects!

---

## 🐳 Run with Docker

```powershell
docker build -t openslate .
docker run -d -p 8501:8501 `
  -v "${PWD}/data:/app/data" `
  --name openslate openslate
```
Mount `/app/data` as a persistent volume on cloud hosts (e.g., Railway, Render, Fly.io, or an always-free VPS) to preserve uploaded files, SQLite metadata, and ChromaDB embeddings across restarts.

---

## ⚠️ Free-Tier Limitations (Streamlit Community Cloud)

- **Ephemeral storage:** Files, SQLite projects, chats, and ChromaDB vectors reset when the container restarts, redeploys, or wakes from sleep.
- **Idle sleep:** Apps sleep after inactivity and take ~30–60 seconds to wake on the next visit.
- **Low RAM (~690 MB – 2.7 GB):** Use the default **Hybrid `pdfplumber` + Gemini Vision (Cloud)** parser mode on Streamlit Cloud; switch to **Unstructured `hi_res`** only on local machines or high-RAM servers.
- **Gemini free-tier rate limits:** Large PDFs (e.g., 50+ pages) are embedded in paced batches of 40 chunks to stay under the 100 embed requests/min quota — keep the browser tab open until the pipeline shows **Ready**.

---

## 🔐 Security Notes

- Never commit `.env` or API keys to GitHub (`.gitignore` already excludes `.env`, `data/`, and `.venv/`).
- Public deployments do **not** read `st.secrets["GOOGLE_API_KEY"]` globally — every visitor must supply their own key.
- If running on a persistent server with multiple users, `owner_id` isolates sessions within SQLite; for production authentication, place an auth layer (SSO/OAuth or reverse proxy) in front of the app.

---

## 📄 License

MIT — feel free to use, customize, and deploy!
