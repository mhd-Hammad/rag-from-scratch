"""
Chunker — splits documents into smaller retrievable pieces.

Three strategies implemented:
1. Fixed size with overlap — simple character-based splitting
2. Recursive character — splits on natural boundaries (paragraphs, lines, sentences)
3. Section-aware — splits on numbered headings for structured documents
"""

import re


def chunk_fixed_size(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    """Split text into fixed-size chunks with overlap between adjacent chunks."""
    chunks = []
    step = chunk_size - overlap

    for i in range(0, len(text), step):
        chunk = text[i:i + chunk_size]
        if chunk.strip():
            chunks.append(chunk)

    return chunks


def chunk_recursive(text: str, chunk_size: int = 500, separators: list[str] | None = None) -> list[str]:
    """
    Split text on natural boundaries, trying the biggest separator first.
    Falls back to finer separators when pieces are still too large.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " "]

    chunks = []

    if len(text) <= chunk_size:
        if text.strip():
            chunks.append(text.strip())
        return chunks

    if not separators:
        for i in range(0, len(text), chunk_size):
            piece = text[i:i + chunk_size]
            if piece.strip():
                chunks.append(piece.strip())
        return chunks

    current_separator = separators[0]
    remaining_separators = separators[1:]
    pieces = text.split(current_separator)

    current_chunk = ""
    for piece in pieces:
        if len(current_chunk) + len(piece) + len(current_separator) > chunk_size:
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
            if len(piece) > chunk_size:
                sub_chunks = chunk_recursive(piece, chunk_size, remaining_separators)
                chunks.extend(sub_chunks)
                current_chunk = ""
            else:
                current_chunk = piece
        else:
            if current_chunk:
                current_chunk += current_separator + piece
            else:
                current_chunk = piece

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


def chunk_by_sections(text: str) -> list[str]:
    """Split text on numbered section headings (e.g., '1. Core Architecture')."""
    sections = re.split(r'\n(?=\d+\.\s)', text)
    return [s.strip() for s in sections if s.strip()]


def chunk_documents(documents: list[dict], strategy: str = "sections",
                    chunk_size: int = 500, overlap: int = 50) -> list[dict]:
    """
    Chunk all documents using the specified strategy.
    Returns list of chunks with text and metadata (source, chunk_id, strategy).
    """
    all_chunks = []

    for doc in documents:
        text = doc["text"]
        source = doc["metadata"]["source"]

        if strategy == "fixed":
            raw_chunks = chunk_fixed_size(text, chunk_size, overlap)
        elif strategy == "recursive":
            raw_chunks = chunk_recursive(text, chunk_size)
        elif strategy == "sections":
            raw_chunks = chunk_by_sections(text)
        else:
            raise ValueError(f"Unknown strategy: {strategy}. Use 'fixed', 'recursive', or 'sections'.")

        for i, chunk_text in enumerate(raw_chunks):
            all_chunks.append({
                "text": chunk_text,
                "metadata": {"source": source, "chunk_id": i, "strategy": strategy}
            })

    return all_chunks
