from __future__ import annotations
import chromadb
from chromadb.config import Settings as ChromaSettings
from .config import settings
from .utils import ensure_dir

class LocalChromaStore:
    def __init__(self):
        ensure_dir(settings.CHROMA_DIR)
        self.client = chromadb.PersistentClient(
            path=settings.CHROMA_DIR,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=settings.COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, ids, docs, embeddings, metadatas) -> None:
        self.collection.add(ids=ids, documents=docs, embeddings=embeddings, metadatas=metadatas)

    def query(self, embedding, top_k: int, where=None) -> dict:
        return self.collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

    def delete_tenant(self, tenant: str) -> None:
        self.collection.delete(where={"tenant": tenant})

    def reset_collection(self) -> None:
        # Drops the collection completely and recreates it.
        self.client.delete_collection(settings.COLLECTION)
        self.collection = self.client.get_or_create_collection(
            name=settings.COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
