from __future__ import annotations
from google import genai
from google.genai import types
from .config import settings

def get_client() -> genai.Client:
    if settings.GEMINI_API_KEY:
        return genai.Client(api_key=settings.GEMINI_API_KEY)
    return genai.Client()

class GeminiEmbedder:
    def __init__(self):
        self.client = get_client()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        cfg = None
        if settings.EMBED_DIM and settings.EMBED_DIM != 3072:
            cfg = types.EmbedContentConfig(output_dimensionality=settings.EMBED_DIM)
        resp = self.client.models.embed_content(
            model=settings.EMBED_MODEL,
            contents=texts,
            config=cfg,
        )
        return [e.values for e in resp.embeddings]

class GeminiLLM:
    def __init__(self):
        self.client = get_client()

    def generate(self, prompt: str, temperature: float = 0.2) -> str:
        resp = self.client.models.generate_content(
            model=settings.LLM_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature),
        )
        return resp.text or ""
