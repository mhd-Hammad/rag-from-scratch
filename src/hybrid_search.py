"""Hybrid Search — combines Semantic + BM25 using Reciprocal Rank Fusion (RRF)."""

import numpy as np
from retriever import cosine_similarity
from bm25 import BM25


def hybrid_retrieve(query_vector: np.ndarray, chunk_vectors: np.ndarray,
                    chunks: list[dict], bm25_index: BM25, query: str,
                    top_k: int = 5, k: int = 60, beta: float = 0.7) -> list[dict]:
    """
    Hybrid search: semantic + BM25 combined with weighted RRF.
    
    RRF formula: beta * 1/(k + semantic_rank) + (1-beta) * 1/(k + bm25_rank)
    beta=0.7 means 70% weight on semantic, 30% on keyword.
    """
    num_chunks = len(chunks)

    # Semantic rankings
    semantic_scores = [(i, cosine_similarity(query_vector, cv)) for i, cv in enumerate(chunk_vectors)]
    semantic_scores.sort(key=lambda x: x[1], reverse=True)
    semantic_rank = {idx: rank for rank, (idx, _) in enumerate(semantic_scores, 1)}

    # BM25 rankings
    bm25_scores = bm25_index.score(query)
    bm25_ranked = sorted(enumerate(bm25_scores), key=lambda x: x[1], reverse=True)
    bm25_rank = {idx: rank for rank, (idx, _) in enumerate(bm25_ranked, 1)}

    # RRF fusion
    rrf_scores = []
    for i in range(num_chunks):
        sem_r = semantic_rank.get(i, num_chunks)
        bm25_r = bm25_rank.get(i, num_chunks)
        rrf = beta * (1 / (k + sem_r)) + (1 - beta) * (1 / (k + bm25_r))
        rrf_scores.append((i, rrf))

    rrf_scores.sort(key=lambda x: x[1], reverse=True)

    results = []
    for i, rrf_score in rrf_scores[:top_k]:
        results.append({
            "text": chunks[i]["text"],
            "metadata": chunks[i]["metadata"],
            "score": float(rrf_score),
            "semantic_rank": semantic_rank.get(i, -1),
            "bm25_rank": bm25_rank.get(i, -1)
        })

    return results
