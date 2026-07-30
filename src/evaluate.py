"""Evaluation — compares retrieval strategies using Hit Rate, MRR, and Avg Score."""

from document_loader import load_documents
from chunker import chunk_documents
from embedder import load_embedding_model, embed_chunks, embed_query
from retriever import retrieve
from hybrid_search import hybrid_retrieve
from bm25 import BM25


TEST_CASES = [
    {"query": "what is BM25?", "expected": "BM25", "topic": "keyword search"},
    {"query": "how does semantic search work?", "expected": "Embedding Models", "topic": "semantic"},
    {"query": "what is reranking?", "expected": "post-retrieval", "topic": "reranking"},
    {"query": "RAG vs fine-tuning", "expected": "Fine-Tuning", "topic": "comparison"},
    {"query": "what is HNSW?", "expected": "Hierarchical Navigable", "topic": "ANN"},
    {"query": "how to handle hallucinations", "expected": "Hallucinate", "topic": "hallucination"},
    {"query": "what is HyDE?", "expected": "Hypothetical Document", "topic": "query optimization"},
    {"query": "chunking strategies", "expected": "Chunk", "topic": "chunking"},
    {"query": "what is cosine similarity?", "expected": "Cosine Similarity", "topic": "embeddings"},
    {"query": "explain contrastive learning", "expected": "Positive pairs", "topic": "training"},
    {"query": "what is ColBERT?", "expected": "ColBERT", "topic": "encoding"},
    {"query": "agentic RAG patterns", "expected": "Agentic", "topic": "agentic"},
    {"query": "precision and recall", "expected": "Precision", "topic": "evaluation"},
    {"query": "how does RRF work?", "expected": "Reciprocal Rank Fusion", "topic": "hybrid"},
    {"query": "context window management", "expected": "Context Budget", "topic": "LLM config"},
]


def evaluate_retrieval(retrieval_fn, name: str, top_k: int = 3) -> dict:
    """Run test cases through a retrieval function and measure performance."""
    hits = 0
    reciprocal_ranks = []
    scores = []
    details = []

    for test in TEST_CASES:
        query = test["query"]
        expected = test["expected"].lower()
        results = retrieval_fn(query)[:top_k]

        hit = False
        rank_found = 0
        for rank, r in enumerate(results, 1):
            if expected in r["text"].lower():
                hit = True
                rank_found = rank
                scores.append(r["score"])
                break

        if hit:
            hits += 1
            reciprocal_ranks.append(1.0 / rank_found)
        else:
            reciprocal_ranks.append(0.0)

        details.append({
            "query": query, "hit": hit,
            "rank": rank_found if hit else "-",
            "top_score": results[0]["score"] if results else 0
        })

    hit_rate = hits / len(TEST_CASES)
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)
    avg_score = sum(scores) / len(scores) if scores else 0

    return {"name": name, "hit_rate": hit_rate, "hits": hits,
            "total": len(TEST_CASES), "mrr": mrr, "avg_score": avg_score, "details": details}


def print_results(result: dict):
    """Pretty print evaluation results."""
    print(f"\n{'=' * 60}")
    print(f"  {result['name']}")
    print(f"{'=' * 60}")
    print(f"  Hit Rate (Recall@3): {result['hit_rate']:.1%} ({result['hits']}/{result['total']})")
    print(f"  MRR: {result['mrr']:.3f} | Avg Score (hits): {result['avg_score']:.3f}")
    print(f"\n  {'Query':<35} {'Hit':<5} {'Rank':<6} {'Top Score':<10}")
    print(f"  {'-'*55}")
    for d in result["details"]:
        mark = "✓" if d["hit"] else "✗"
        print(f"  {d['query']:<35} {mark:<5} {str(d['rank']):<6} {d['top_score']:.3f}")


if __name__ == "__main__":
    print("Loading data and models...")
    docs = load_documents("data")
    model = load_embedding_model()

    # Config A: Sections + Semantic
    chunks_sec = chunk_documents(docs, strategy="sections")
    vectors_sec = embed_chunks(model, chunks_sec)
    bm25_sec = BM25(chunks_sec)

    def search_semantic(q):
        return retrieve(embed_query(model, q), vectors_sec, chunks_sec, top_k=5)

    def search_hybrid(q):
        return hybrid_retrieve(embed_query(model, q), vectors_sec, chunks_sec, bm25_sec, q, top_k=5)

    # Config C: Recursive + Semantic
    chunks_rec = chunk_documents(docs, strategy="recursive", chunk_size=500)
    vectors_rec = embed_chunks(model, chunks_rec)

    def search_recursive(q):
        return retrieve(embed_query(model, q), vectors_rec, chunks_rec, top_k=5)

    # Run evaluations
    results = [
        evaluate_retrieval(search_semantic, "A: Sections + Semantic Only"),
        evaluate_retrieval(search_hybrid, "B: Sections + Hybrid (Semantic + BM25)"),
        evaluate_retrieval(search_recursive, "C: Recursive (500) + Semantic Only"),
    ]

    for r in results:
        print_results(r)

    # Summary
    print(f"\n{'=' * 60}")
    print(f"  SUMMARY")
    print(f"{'=' * 60}")
    print(f"  {'Config':<45} {'Hit Rate':<10} {'MRR':<8}")
    print(f"  {'-'*60}")
    for r in results:
        print(f"  {r['name']:<45} {r['hit_rate']:.1%}      {r['mrr']:.3f}")
    best = max(results, key=lambda x: x['hit_rate'])
    print(f"\n  Winner: {best['name']} ({best['hit_rate']:.1%} hit rate)")
