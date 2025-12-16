from __future__ import annotations
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from rag_engine.config import settings
from rag_engine.ingest import Ingestor
from rag_engine.rag import RAGService
from .schemas import IngestTextRequest, IngestResponse, ChatRequest, ChatResponse, SourceChunk
import shutil
from rag_engine.utils import safe_join
from rag_engine.store import LocalChromaStore

app = FastAPI(title="Local RAG Backend (Gemini + Chroma)", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Warm singletons (performance)
ingestor = Ingestor()
rag = RAGService()

@app.get("/health")
def health():
    return {"status": "ok", "default_tenant": settings.DEFAULT_TENANT}

@app.post("/ingest/text", response_model=IngestResponse)
def ingest_text(req: IngestTextRequest):
    doc_id, n = ingestor.ingest_text(req.tenant, req.source_name, req.text)
    if n == 0:
        raise HTTPException(status_code=400, detail="No text extracted/chunked.")
    return IngestResponse(doc_id=doc_id, chunks_indexed=n)

@app.post("/ingest/pdf", response_model=IngestResponse)
async def ingest_pdf(tenant: str, file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF supported for this endpoint")
    pdf_bytes = await file.read()
    doc_id, n = ingestor.ingest_pdf(tenant, file.filename, pdf_bytes)
    if n == 0:
        raise HTTPException(status_code=400, detail="No extractable text found in PDF.")
    return IngestResponse(doc_id=doc_id, chunks_indexed=n)

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    answer, sources = rag.chat(req.tenant, req.question, top_k=req.top_k)

    if not req.include_sources:
        return ChatResponse(answer=answer, sources=[])

    out_sources = []
    for s in sources:
        snippet = ""
        if req.include_snippets:
            snippet = (s.snippet or "")[: req.snippet_max_chars]

        out_sources.append(
            SourceChunk(
                source_id=s.source_id,
                source_name=s.source_name,
                doc_id=s.doc_id,
                page=s.page,
                snippet=snippet,
            )
        )

    return ChatResponse(answer=answer, sources=out_sources)

store = LocalChromaStore()

@app.post("/admin/clear-tenant")
def clear_tenant(tenant: str):
    # delete vectors
    store.delete_tenant(tenant)

    # delete raw PDFs for tenant
    tenant_dir = safe_join(settings.DATA_DIR, tenant)
    shutil.rmtree(tenant_dir, ignore_errors=True)

    return {"ok": True, "tenant": tenant}


@app.post("/admin/reset-all")
def reset_all():
    # delete vector DB collection
    store.reset_collection()

    # delete raw docs
    shutil.rmtree(settings.DATA_DIR, ignore_errors=True)

    return {"ok": True}

