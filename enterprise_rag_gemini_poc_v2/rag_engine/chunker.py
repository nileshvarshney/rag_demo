from __future__ import annotations
import re
from dataclasses import dataclass
from .config import settings

@dataclass
class Chunk:
    text: str
    page: int | None = None

def clean_text(t: str) -> str:
    t = t.replace("\u00ad", "")
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()

def chunk_text(text: str, page: int | None = None) -> list[Chunk]:
    text = clean_text(text)
    if not text:
        return []
    max_chars = settings.CHUNK_MAX_CHARS
    overlap = settings.CHUNK_OVERLAP

    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(Chunk(text=chunk, page=page))
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks
