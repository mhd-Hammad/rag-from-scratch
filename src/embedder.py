"""Embedder — converts text chunks into 384-dimensional vectors using sentence-transformers."""

import numpy as np
from sentence_transformers import SentenceTransformer


def load_embedding_model(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    """Load the embedding model (downloads ~80MB on first run, cached after)."""
    return SentenceTransformer(model_name)


def embed_texts(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    """Embed a list of texts into vectors. Returns shape (n, 384)."""
    vectors = model.encode(texts, show_progress_bar=True)
    return np.array(vectors)


def embed_chunks(model: SentenceTransformer, chunks: list[dict]) -> np.ndarray:
    """Embed all chunks. Vector at index i corresponds to chunks[i]."""
    texts = [chunk["text"] for chunk in chunks]
    return embed_texts(model, texts)


def embed_query(model: SentenceTransformer, query: str) -> np.ndarray:
    """Embed a single query string. Returns shape (384,)."""
    return np.array(model.encode(query))
