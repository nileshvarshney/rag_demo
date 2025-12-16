from __future__ import annotations
import hashlib
import os
from pathlib import Path

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)

def safe_join(root: str, *parts: str) -> str:
    root_abs = os.path.abspath(root)
    out = os.path.abspath(os.path.join(root_abs, *parts))
    if not out.startswith(root_abs):
        raise ValueError("Invalid path")
    return out
