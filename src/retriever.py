"""Retriever — brute-force semantic search using cosine similarity."""

import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors. Returns -1 to 1."""
    dot_product = np.dot(a, b)
    magnitude_a = np.linalg.norm(a)
    magnitude_b = np.linalg.norm(b)

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


def retrieve(query_vector: np.ndarray, chunk_vectors: np.ndarray,
             chunks: list[dict], top_k: int = 5) -> list[dict]:
    """
    Find the top-k most similar chunks to the query using cosine similarity.
    Returns results sorted by score (highest first).
    """
    scores = []
    for i, chunk_vector in enumerate(chunk_vectors):
        score = cosine_similarity(query_vector, chunk_vector)
        scores.append((i, score))

    scores.sort(key=lambda x: x[1], reverse=True)

    results = []
    for i, score in scores[:top_k]:
        results.append({
            "text": chunks[i]["text"],
            "metadata": chunks[i]["metadata"],
            "score": float(score)
        })

    return results
