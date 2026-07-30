"""Document Loader — reads text files from a directory into structured documents."""

import os


def load_text_file(file_path: str) -> str:
    """Read a single text file and return its contents."""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def load_documents(data_dir: str) -> list[dict]:
    """
    Load all .txt files from a directory.
    
    Returns list of documents: {"text": "...", "metadata": {"source": "...", "path": "..."}}
    """
    documents = []
    
    for filename in os.listdir(data_dir):
        if filename.endswith(".txt"):
            file_path = os.path.join(data_dir, filename)
            text = load_text_file(file_path)
            documents.append({
                "text": text,
                "metadata": {"source": filename, "path": file_path}
            })
    
    return documents
