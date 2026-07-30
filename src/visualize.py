"""Visualize Embeddings — PCA projection of chunks and queries into 2D space."""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def visualize_embeddings(chunk_vectors: np.ndarray, chunks: list[dict],
                         query_vectors: list[np.ndarray] | None = None,
                         query_labels: list[str] | None = None):
    """Plot chunks as dots in 2D space with optional query points."""
    pca = PCA(n_components=2)

    if query_vectors:
        all_vectors = np.vstack([chunk_vectors] + [v.reshape(1, -1) for v in query_vectors])
        all_2d = pca.fit_transform(all_vectors)
        chunks_2d = all_2d[:len(chunk_vectors)]
        queries_2d = all_2d[len(chunk_vectors):]
    else:
        chunks_2d = pca.fit_transform(chunk_vectors)
        queries_2d = None

    plt.figure(figsize=(14, 10))
    plt.scatter(chunks_2d[:, 0], chunks_2d[:, 1],
                c='steelblue', s=100, alpha=0.7, edgecolors='black', linewidth=0.5)

    for i, (x, y) in enumerate(chunks_2d):
        plt.annotate(f"{i}: {chunks[i]['text'][:30]}...", (x, y),
                     fontsize=7, alpha=0.8, xytext=(5, 5), textcoords='offset points')

    if queries_2d is not None and query_labels:
        plt.scatter(queries_2d[:, 0], queries_2d[:, 1],
                    c='red', s=200, marker='*', zorder=5, edgecolors='black')
        for i, (x, y) in enumerate(queries_2d):
            plt.annotate(f"Q: {query_labels[i]}", (x, y), fontsize=9,
                         color='red', fontweight='bold', xytext=(8, 8), textcoords='offset points')

    plt.title("Chunk Embeddings in 2D (PCA projection)\nBlue = chunks, Red stars = queries")
    plt.xlabel("PCA Dimension 1")
    plt.ylabel("PCA Dimension 2")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("embedding_visualization.png", dpi=150, bbox_inches='tight')
    print("Saved: embedding_visualization.png")
    plt.show()


def visualize_scores(query: str, chunks: list[dict], scores: list[float]):
    """Bar chart of similarity scores for all chunks against a query."""
    plt.figure(figsize=(14, 6))
    labels = [f"{i}: {chunks[i]['text'][:25]}..." for i in range(len(scores))]
    colors = ['green' if s > 0.4 else 'orange' if s > 0.25 else 'red' for s in scores]

    plt.barh(range(len(scores)), scores, color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)
    plt.yticks(range(len(scores)), labels, fontsize=7)
    plt.xlabel("Cosine Similarity Score")
    plt.title(f"Retrieval Scores for: '{query}'\nGreen > 0.4 | Orange > 0.25 | Red < 0.25")
    plt.axvline(x=0.4, color='green', linestyle='--', alpha=0.5, label='Good threshold')
    plt.axvline(x=0.25, color='orange', linestyle='--', alpha=0.5, label='Weak threshold')
    plt.legend()
    plt.tight_layout()
    plt.savefig("score_distribution.png", dpi=150, bbox_inches='tight')
    print("Saved: score_distribution.png")
    plt.show()


if __name__ == "__main__":
    from document_loader import load_documents
    from chunker import chunk_documents
    from embedder import load_embedding_model, embed_chunks, embed_query
    from retriever import cosine_similarity

    docs = load_documents("data")
    chunks = chunk_documents(docs, strategy="sections")
    model = load_embedding_model()
    chunk_vectors = embed_chunks(model, chunks)

    queries = ["what is BM25?", "how does HNSW work?", "RAG vs fine-tuning", "reranking"]
    query_vectors = [embed_query(model, q) for q in queries]

    visualize_embeddings(chunk_vectors, chunks, query_vectors, queries)

    test_query = "what is BM25?"
    test_vector = embed_query(model, test_query)
    scores = [cosine_similarity(test_vector, cv) for cv in chunk_vectors]
    visualize_scores(test_query, chunks, scores)
