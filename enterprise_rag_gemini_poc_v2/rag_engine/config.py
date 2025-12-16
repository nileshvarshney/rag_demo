from __future__ import annotations
from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class Settings:
    GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-2.5-flash")
    EMBED_MODEL: str = os.getenv("EMBED_MODEL", "gemini-embedding-001")
    EMBED_DIM: int = int(os.getenv("EMBED_DIM", "3072"))

    DEFAULT_TENANT: str = os.getenv("DEFAULT_TENANT", "default")

    CHROMA_DIR: str = os.getenv("CHROMA_DIR", ".chroma")
    DATA_DIR: str = os.getenv("DATA_DIR", "./data/raw")
    COLLECTION: str = os.getenv("COLLECTION", "rag_chunks")

    CHUNK_MAX_CHARS: int = int(os.getenv("CHUNK_MAX_CHARS", "1200"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "150"))

settings = Settings()
