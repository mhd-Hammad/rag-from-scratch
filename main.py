"""
RAG From Scratch — Complete Pipeline

Knowledge base: RAG course notes covering 18 topics (retrieval, embeddings,
chunking, search algorithms, LLM configuration, evaluation, and more).

Pipeline: Load → Chunk (section-aware) → Embed (MiniLM-384d) → 
          Retrieve (Hybrid: Semantic + BM25 + RRF) → Generate (Groq LLM)
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from document_loader import load_documents
from chunker import chunk_documents
from embedder import load_embedding_model, embed_chunks, embed_query
from hybrid_search import hybrid_retrieve
from bm25 import BM25
from generator import generate


def build_index(data_dir: str = "data", strategy: str = "sections"):
    """Build the search index: load, chunk, embed, and create BM25 index."""
    print("Loading documents...")
    docs = load_documents(data_dir)

    print(f"Chunking (strategy: {strategy})...")
    chunks = chunk_documents(docs, strategy=strategy)

    print("Loading embedding model...")
    model = load_embedding_model()

    print("Embedding chunks...")
    chunk_vectors = embed_chunks(model, chunks)

    print("Building BM25 index...")
    bm25_index = BM25(chunks)

    print(f"Ready! {len(chunks)} chunks indexed.\n")
    return model, chunks, chunk_vectors, bm25_index


def ask(query: str, model, chunks, chunk_vectors, bm25_index, top_k: int = 3):
    """Run the full RAG pipeline: retrieve + generate."""
    query_vector = embed_query(model, query)
    results = hybrid_retrieve(query_vector, chunk_vectors, chunks, bm25_index, query, top_k=top_k)
    answer = generate(query, results)
    return answer, results


def main():
    """Interactive RAG Q&A loop."""
    model, chunks, chunk_vectors, bm25_index = build_index()

    print("=" * 60)
    print("  RAG Q&A — Ask questions about RAG (type 'quit' to exit)")
    print("=" * 60)

    while True:
        query = input("\nYou: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue

        try:
            answer, results = ask(query, model, chunks, chunk_vectors, bm25_index)
            print(f"\nAssistant: {answer}")
            print(f"\n  [Sources:]")
            for i, r in enumerate(results, 1):
                print(f"  {i}. (sem:{r['semantic_rank']}, bm25:{r['bm25_rank']}) "
                      f"{r['text'][:60]}...")
        except Exception as e:
            print(f"\nError: {e}")


if __name__ == "__main__":
    main()
