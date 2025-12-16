# Local Enterprise-style RAG (Separated RAG Engine + UI)
This version separates the **RAG backend** from **Streamlit/Gradio UI** for better performance:
- RAG backend loads Gemini client + Chroma once and stays warm.
- UI just calls backend endpoints (fast, no repeated initialization).
- Supports PDF + TXT/MD ingestion with citations (page numbers for PDFs).

## 1) Setup
```bash
cd enterprise-rag-gemini-poc-v2
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# set GEMINI_API_KEY
```

## 2) Start RAG backend (FastAPI)
```bash
uvicorn rag_server.app:app --host 127.0.0.1 --port 8000 --reload
```

Check:
```bash
curl http://127.0.0.1:8000/health
```

## 3) Run Streamlit UI
```bash
streamlit run ui_streamlit/app.py
```

## 4) Run Gradio UI
```bash
python ui_gradio/app.py
```

## Data locations
- Vector DB: `./.chroma/`
- Raw docs: `./data/raw/<tenant>/`

---

# Steps to build RAG (what this repo implements)

## Step A — Extract text
- PDFs: extract page-wise text (page numbers preserved)
- Text: read as-is (UTF-8 best effort)

## Step B — Clean + chunk
- Normalize whitespace, remove soft hyphens, collapse empty lines
- Chunk by character length with overlap (configurable)

## Step C — Embed
- Use `gemini-embedding-001` for chunk embeddings

## Step D — Store vectors + metadata
- Store embeddings in local Chroma (persistent)
- Metadata includes: tenant, doc_id, source_name, page, chunk_index, type

## Step E — Retrieve
- Embed question
- Query Chroma with tenant filter (top_k)
- Collect top chunks as SOURCES

## Step F — Generate grounded answer
- Prompt Gemini 2.5 Flash with:
  - strict “answer only from sources”
  - inline citations like [S1], [S2]
- Return answer + source snippets

---

## POC Improvements you can add next
- Duplicate prevention & delete-by-doc_id
- Hybrid retrieval (BM25 + vectors)
- Background indexing queue (async)
- RBAC/ACL per doc (filter at retrieval)
- Eval set + regression tests for RAG quality
