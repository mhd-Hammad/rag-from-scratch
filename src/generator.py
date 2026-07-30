"""Generator — builds prompts and calls Groq LLM to generate answers from context."""

import os
import requests
from dotenv import load_dotenv

load_dotenv()


def get_api_key() -> str:
    """Get Groq API key from environment variables."""
    key = os.getenv("GROQ_API_KEY")
    if not key or key == "your_groq_api_key_here":
        raise ValueError(
            "Please set your GROQ_API_KEY in the .env file.\n"
            "Get a free key from: https://console.groq.com"
        )
    return key


def build_prompt(query: str, retrieved_chunks: list[dict]) -> list[dict]:
    """Build the LLM message list with system instruction, context, and query."""
    context_parts = [f"[Source {i}]: {chunk['text']}" for i, chunk in enumerate(retrieved_chunks, 1)]
    context = "\n\n".join(context_parts)

    return [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant that answers questions based ONLY on the provided context. "
                "If the answer is not found in the context, say 'I don't have enough information to answer that.' "
                "When answering, reference which source number supports your answer. "
                "Keep answers concise and direct."
            )
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {query}"
        }
    ]


def generate(query: str, retrieved_chunks: list[dict],
             model: str = "llama-3.1-8b-instant",
             temperature: float = 0.1, max_tokens: int = 500) -> str:
    """Generate an answer using Groq API. Low temperature for factual responses."""
    api_key = get_api_key()
    messages = build_prompt(query, retrieved_chunks)

    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    )

    if response.status_code != 200:
        raise Exception(f"Groq API error ({response.status_code}): {response.text}")

    return response.json()["choices"][0]["message"]["content"]
