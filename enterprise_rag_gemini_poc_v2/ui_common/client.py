from __future__ import annotations
import os
import requests
from dotenv import load_dotenv

load_dotenv()

SERVER = os.getenv("RAG_SERVER_URL", "http://127.0.0.1:8000")

def ingest_text(tenant: str, source_name: str, text: str) -> dict:
    r = requests.post(
        f"{SERVER}/ingest/text",
        json={"tenant": tenant, "source_name": source_name, "text": text},
        timeout=300,
    )
    r.raise_for_status()
    return r.json()

def ingest_pdf(tenant: str, filename: str, pdf_bytes: bytes) -> dict:
    files = {"file": (filename, pdf_bytes, "application/pdf")}
    r = requests.post(
        f"{SERVER}/ingest/pdf",
        params={"tenant": tenant},
        files=files,
        timeout=300,
    )
    r.raise_for_status()
    return r.json()

def chat(
    tenant: str,
    question: str,
    top_k: int = 8,
    include_sources: bool = True,
    include_snippets: bool = False,
    snippet_max_chars: int = 200,
) -> dict:
    r = requests.post(
        f"{SERVER}/chat",
        json={
            "tenant": tenant,
            "question": question,
            "top_k": top_k,
            "include_sources": include_sources,
            "include_snippets": include_snippets,
            "snippet_max_chars": snippet_max_chars,
        },
        timeout=300,
    )
    r.raise_for_status()
    return r.json()

