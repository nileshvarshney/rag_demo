from __future__ import annotations
from rag_engine.config import settings
from rag_engine.utils import sha256_bytes, sha256_text, ensure_dir, safe_join
from rag_engine.loaders import extract_pdf_pages
from rag_engine.chunker import chunk_text
from rag_engine.gemini import GeminiEmbedder
from rag_engine.store import LocalChromaStore


class Ingestor:
    def __init__(self):
        self.embedder = GeminiEmbedder()
        self.store = LocalChromaStore()

    def ingest_text(self, tenant: str, source_name: str, text: str) -> tuple[str, int]:
        doc_id = f"text:{sha256_text(text)}"
        chunks = chunk_text(text, page=None)
        if not chunks:
            return doc_id, 0

        texts = [c.text for c in chunks]
        vecs = self.embedder.embed_texts(texts)

        ids, metas = [], []
        for i, _c in enumerate(chunks):
            ids.append(f"{doc_id}:{i}")
            # IMPORTANT: do NOT store None values in Chroma metadata
            metas.append(
                {
                    "tenant": tenant,
                    "doc_id": doc_id,
                    "source_name": source_name,
                    "chunk_index": i,
                    "type": "text",
                }
            )

        self.store.add(ids=ids, docs=texts, embeddings=vecs, metadatas=metas)
        return doc_id, len(ids)

    def ingest_pdf(self, tenant: str, source_name: str, pdf_bytes: bytes) -> tuple[str, int]:
        doc_hash = sha256_bytes(pdf_bytes)
        doc_id = f"pdf:{doc_hash}"

        ensure_dir(settings.DATA_DIR)
        tenant_dir = safe_join(settings.DATA_DIR, tenant)
        ensure_dir(tenant_dir)
        out_path = safe_join(tenant_dir, f"{doc_hash}.pdf")
        with open(out_path, "wb") as f:
            f.write(pdf_bytes)

        pages = extract_pdf_pages(pdf_bytes)

        all_chunks = []
        for page_num, page_text in pages:
            all_chunks.extend(chunk_text(page_text, page=page_num))

        if not all_chunks:
            return doc_id, 0

        texts = [c.text for c in all_chunks]
        vecs = self.embedder.embed_texts(texts)

        ids, metas = [], []
        for i, c in enumerate(all_chunks):
            ids.append(f"{doc_id}:{i}")
            # page is int here (good)
            metas.append(
                {
                    "tenant": tenant,
                    "doc_id": doc_id,
                    "source_name": source_name,
                    "page": int(c.page) if c.page is not None else -1,
                    "chunk_index": i,
                    "type": "pdf",
                }
            )

        self.store.add(ids=ids, docs=texts, embeddings=vecs, metadatas=metas)
        return doc_id, len(ids)
