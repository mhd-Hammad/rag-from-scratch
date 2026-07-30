# RAG From Scratch — Experiments & Findings

Built a complete RAG pipeline from scratch (no LangChain, no LlamaIndex) to understand how each component impacts retrieval quality.

## Data

Structured RAG course notes — single text file, ~9000 characters, 18 numbered sections covering: search algorithms, embeddings, chunking, vector databases, reranking, query optimization, hallucination handling, agentic RAG, and more.

## What Was Tested

| Component | Variants |
|-----------|----------|
| Chunking | Fixed-size (300 chars), Recursive (500 chars), Section-aware |
| Search | Semantic only, BM25 only, Hybrid (RRF fusion β=0.7) |
| Embedding | all-MiniLM-L6-v2 (384 dims, local) |
| LLM | Groq llama-3.1-8b-instant |

## Results

| Configuration | Hit Rate | MRR |
|--------------|----------|-----|
| Sections + Semantic | 80.0% | 0.667 |
| **Sections + Hybrid** | **93.3%** | **0.822** |
| Recursive + Semantic | 86.7% | 0.822 |

## Key Findings

1. **Chunking > everything else.** Section-aware splitting improved scores by 50-100% over recursive. Mixed-topic chunks dilute embeddings.
2. **Semantic search fails on exact terms.** "HyDE" (acronym), "Core Architecture" (heading) — BM25 catches what embeddings miss.
3. **Hybrid isn't always better.** BM25 adds noise on small datasets through common-word matches. Its value is in catching the queries semantic misses entirely.
4. **Retrieval quality is the ceiling.** When wrong chunks reach the LLM, it either refuses (good) or hallucinates by connecting unrelated content (bad).
5. **Query wording matters hugely.** "hyde" → fails. "HyDE" → works. "hypothetical document embedding" → best score. Same concept, 3 different results.

## Architecture

```
Query → Embed (384d) → Semantic Search + BM25 → RRF Fusion → Top-3 chunks → LLM → Answer
```

## What's Next

Vector DB integration, query rewriting, cross-encoder reranking, larger/messier datasets, FastAPI deployment.
