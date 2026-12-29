# ◈ OpenSlate — Multimodal RAG

[![Streamlit App](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://openslate-multimodal-rag.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Google Gemini](https://img.shields.io/badge/AI-Google%20Gemini-4285F4?logo=google&logoColor=white)](https://aistudio.google.com/)
[![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-orange)](https://www.trychroma.com/)

A dark-mode, responsive **Multimodal Retrieval-Augmented Generation (RAG)** web app built with **Streamlit**, **Google Gemini**, **LangChain**, and **ChromaDB**. Upload **PDFs (including scanned pages & tables)**, **DOCX**, **CSV**, or **Website URLs**, inspect every extracted chunk and AI summary, and chat with inline source citations.

🔗 **Live Demo:** https://openslate-multimodal-rag.streamlit.app/

---

## ✨ Features

- **Bring Your Own Key (BYOK) & Session Privacy**
  - Every visitor connects their own **Google Gemini API key** directly in the main menu (left sidebar) or mobile-friendly welcome screen.
  - Keys are verified live against Gemini, stored **strictly in the current browser session** (`st.session_state`), never written to disk or shared across visitors.
  - Each browser session gets its own **isolated workspace** (`owner_id` scoping in SQLite), so users cannot see or modify each other's projects, documents, or chats.
- **Projects Dashboard**
  - Create, search, open, and safely delete projects (with a confirmation modal) in responsive **Grid** or **List** layouts.
- **Multi-Source Knowledge Base**
  - **PDF** (up to 50 MB) — supports both normal text PDFs and scanned/image-heavy PDFs.
  - **DOCX** — extracts paragraphs and structured HTML tables.
  - **CSV** — splits rows into structured HTML table chunks.
  - **Website URLs** — fetches and parses clean webpage text and tables via `requests` + `BeautifulSoup`.
- **Dual PDF Parsing Modes** *(configurable per project in **Settings**)*
  - **Gemini Vision (Lightweight / Cloud — default on Streamlit Cloud):** Uses `pypdf` + `pypdfium2` (< 100 MB RAM, zero PyTorch). Fast text extraction for standard pages, and automatically routes scanned or image-heavy pages to Gemini Vision for verbatim transcription, HTML table extraction, and page-image previews.
  - **Unstructured `hi_res` (Local / High-RAM):** Uses `unstructured[all-docs]` + `unstructured-inference` with Poppler & Tesseract OCR, matching the original notebook pipeline. Automatically falls back to lightweight parsing if unavailable or out of memory.
- **Processing Pipeline Modal & Chunk Inspector**
  - Step-by-step view: `Save File` → `Queued` → `Partitioning` → `Chunking` → `Summarisation` (live progress counter) → `Vectorization & Storage` → `View Chunks`.
  - Filter chunks by **All / Text / Image / Table**, search content, and inspect raw text, Markdown-rendered **AI Summaries**, formatted **HTML Tables**, and extracted **Images** inside the Detail Inspector.
  - Built-in **rate-limit-safe batched embeddings** (with retry/backoff for Gemini free-tier 100 RPM limits) and a **Retry Vectorization** button for resuming failed embedding steps without re-parsing.
- **Multimodal Chat with Citations**
  - Multi-turn conversational Q&A with history carryover, automatic chat titling, and collapsible **Sources & Retrieved Chunks** showing page numbers, content badges, HTML tables, and extracted images.
  - Answer prompt explicitly cross-checks extracted HTML tables against raw chunk text for improved accuracy on multi-page tables.
- **Responsive Dark-Mode UI**
  - Styled for desktop, laptop (`≤1280px`), tablet (`≤1024px`), and mobile (`≤768px`) viewports.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend / App Server | Streamlit (custom dark-mode CSS, responsive breakpoints) |
| LLM & Vision | Google Gemini (`gemini-3.5-flash-lite` by default, configurable) |
| Embeddings | Google Gemini Embeddings (`gemini-embedding-001`, 3072-dim) |
| Vector Store | ChromaDB (per-project cosine collection, local persistence) |
| Metadata & Chunk DB | SQLite (`data/openslate.db`) with cascade deletes |
| Cloud Parsing (Default) | `pypdf`, `pypdfium2`, `Pillow`, `python-docx`, `BeautifulSoup`, `requests`, Gemini Vision |
| Local `hi_res` Parsing (Optional) | `unstructured[all-docs]`, `unstructured-inference`, Poppler, Tesseract OCR |

---

## 📁 Project Structure

```text
openslate-multimodal-rag/
├── app.py                   # Streamlit UI, BYOK gate, modals, routing, and chat view
├── config.py                # Paths, defaults, cloud detection, session key & mask helpers
├── db.py                    # SQLite persistence & owner_id session isolation
├── pipeline.py              # Lightweight Gemini Vision + Unstructured hi_res ingestion & RAG Q&A
├── styles.py                # Custom dark-mode & responsive CSS theme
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

- **Ephemeral storage:** Files, SQLite projects, chats, and ChromaDB vectors reset when the container restarts or wakes from sleep.
- **Idle sleep:** Apps pause after inactivity and take ~30–60 seconds to wake on the next visit.
- **Low RAM (~1 GB):** Use the default **Gemini Vision (Lightweight / Cloud)** parser mode on Streamlit Cloud; switch to **Unstructured `hi_res`** only on local machines or high-RAM servers.
- **Gemini free-tier rate limits:** Large PDFs (e.g., 50+ pages) are embedded in paced batches of 40 chunks to stay under the 100 embed requests/min quota — keep the browser tab open until the pipeline shows **Ready**.

---

## 🔐 Security Notes

- Never commit `.env` or API keys to GitHub (`.gitignore` already excludes `.env`, `data/`, and `.venv/`).
- Public deployments do **not** read `st.secrets["GOOGLE_API_KEY"]` globally — every visitor must supply their own key.
- If running on a persistent server with multiple users, note that `owner_id` isolates sessions within SQLite; for production authentication, place an auth layer (SSO/OAuth or reverse proxy) in front of the app.

---

## 📄 License

MIT — feel free to use, customize, and deploy!
