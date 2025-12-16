from __future__ import annotations
from dataclasses import dataclass
from .gemini import GeminiEmbedder, GeminiLLM
from .store import LocalChromaStore

SYSTEM_RULES = """You are a retrieval-augmented assistant.
You MUST answer using only the provided SOURCES.
If the answer is not in the sources, say: "I don't know based on the provided documents."
Cite sources inline using [S1], [S2], etc.
Keep the answer concise, accurate, and grounded.
"""


@dataclass
class Source:
    source_id: str
    source_name: str
    doc_id: str
    page: int | None
    snippet: str


class RAGService:
    def __init__(self):
        self.embedder = GeminiEmbedder()
        self.llm = GeminiLLM()
        self.store = LocalChromaStore()

    def chat(self, tenant: str, question: str, top_k: int = 8) -> tuple[str, list[Source]]:
        qvec = self.embedder.embed_texts([question])[0]
        res = self.store.query(embedding=qvec, top_k=top_k, where={"tenant": tenant})

        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]

        sources: list[Source] = []
        blocks: list[str] = []
        for i, (d, m) in enumerate(zip(docs, metas), start=1):
            if not d:
                continue
            sid = f"S{i}"
            page = m.get("page", None)
            if page == -1:
                page = None
            page_str = f" (page {page})" if page else ""
            sources.append(
                Source(
                    source_id=sid,
                    source_name=m.get("source_name", ""),
                    doc_id=m.get("doc_id", ""),
                    page=page,
                    snippet=d[:500],
                )
            )
            blocks.append(f"[{sid}] {m.get('source_name','')}{page_str}\n{d}")

        prompt = (
            SYSTEM_RULES
            + "\n\nSOURCES:\n"
            + "\n\n".join(blocks)
            + "\n\nQUESTION:\n"
            + question
            + "\n\nANSWER (with citations like [S1]):"
        )

        ans = self.llm.generate(prompt).strip()
        return ans, sources
