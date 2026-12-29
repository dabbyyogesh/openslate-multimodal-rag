# OpenSlate — Multimodal RAG (Streamlit App)

A dark-mode **Streamlit** web application modeled after the OpenSlate UI, wired directly to the multimodal RAG pipeline from `multi_modal_rag.ipynb`:

- **Projects Dashboard** — create, search, and switch between projects (Grid / List toggle)
- **Project Knowledge Base** — upload **PDF**, **DOCX**, **CSV** (max 50 MB) or ingest **Website URLs**
- **Processing Pipeline Modal** — inspect every stage (`Save File`, `Queued`, `Partitioning`, `Chunking`, `Summarisation` with live `X / Y chunks processed` progress, `Vectorization & Storage`)
- **View Chunks & Detail Inspector** — filter (`All`, `Text`, `Image`, `Table`), search chunks, and inspect raw text, Gemini AI summaries, rendered HTML tables, and extracted base64 images
- **Multimodal Chat View** — ask questions grounded across your project's documents with collapsible citations, inline tables, and extracted images

## Windows Setup

### 1. System dependencies (for `partition_pdf(strategy="hi_res")`)
```powershell
winget install oschwartz10612.Poppler
winget install UB-Mannheim.TesseractOCR
```
*(If Poppler or Tesseract were already installed, make sure they are on your `PATH`. `config.py` also checks `C:\Program Files\Tesseract-OCR` and `C:\poppler\Library\bin` automatically.)*

### 2. Python environment & packages
Use your existing notebook `.venv` or create a new one:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Configure API key
Copy `.env.example` to `.env` and add your free Google AI Studio API key:
```powershell
Copy-Item .env.example .env
```
```env
GOOGLE_API_KEY=your_actual_api_key_here
```

### 4. Run the app
```powershell
streamlit run app.py
```

## Storage & Architecture
All data is stored locally under `data/` (zero cloud services required):
- `data/openslate.db` — SQLite database for projects, sources, full multimodal chunks, conversations, and messages
- `data/uploads/<project_id>/` — uploaded source files
- `data/chroma/project_<project_id>/` — per-project ChromaDB vector store using `gemini-embedding-001` (`hnsw:space: cosine`)
