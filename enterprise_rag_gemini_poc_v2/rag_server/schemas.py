from __future__ import annotations
from pydantic import BaseModel, Field

class IngestTextRequest(BaseModel):
    tenant: str = Field(..., description="Tenant/namespace")
    source_name: str
    text: str

class IngestResponse(BaseModel):
    doc_id: str
    chunks_indexed: int

class ChatRequest(BaseModel):
    tenant: str
    question: str
    top_k: int = 8

    include_sources: bool = True
    include_snippets: bool = False
    snippet_max_chars: int = 200

class SourceChunk(BaseModel):
    source_id: str
    source_name: str
    doc_id: str
    page: int | None = None
    snippet: str

class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
