"""BM25 Keyword Search — pure Python implementation for exact word matching."""

import math
from collections import Counter


def tokenize(text: str) -> list[str]:
    """Lowercase text and split on non-alphanumeric characters."""
    words = []
    current_word = ""
    for char in text.lower():
        if char.isalnum():
            current_word += char
        else:
            if current_word:
                words.append(current_word)
                current_word = ""
    if current_word:
        words.append(current_word)
    return words


class BM25:
    """BM25 index for keyword-based document scoring."""

    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunks = chunks

        self.doc_tokens = [tokenize(chunk["text"]) for chunk in chunks]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avg_doc_length = sum(self.doc_lengths) / len(self.doc_lengths)
        self.num_docs = len(chunks)

        self.doc_freq = {}
        for tokens in self.doc_tokens:
            for term in set(tokens):
                self.doc_freq[term] = self.doc_freq.get(term, 0) + 1

        self.tf = [Counter(tokens) for tokens in self.doc_tokens]

    def _idf(self, term: str) -> float:
        """Inverse Document Frequency — higher for rare terms."""
        df = self.doc_freq.get(term, 0)
        return math.log((self.num_docs - df + 0.5) / (df + 0.5) + 1)

    def score(self, query: str) -> list[float]:
        """Score all chunks against the query. Returns list of scores."""
        query_terms = tokenize(query)
        scores = [0.0] * self.num_docs

        for term in query_terms:
            idf = self._idf(term)
            for i in range(self.num_docs):
                tf = self.tf[i].get(term, 0)
                if tf == 0:
                    continue
                doc_len = self.doc_lengths[i]
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_length)
                scores[i] += idf * (numerator / denominator)

        return scores

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Search and return top-k results sorted by BM25 score."""
        scores = self.score(query)
        scored = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)

        results = []
        for i, score in scored[:top_k]:
            results.append({
                "text": self.chunks[i]["text"],
                "metadata": self.chunks[i]["metadata"],
                "score": score
            })
        return results
