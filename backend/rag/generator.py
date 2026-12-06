"""Prompt building and LLM call for answering with retrieved sections."""
import os
from pathlib import Path
from typing import List

import requests
from dotenv import load_dotenv

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"

SYSTEM_PROMPT = (
    "You are an expert on the EU AI Act (Regulation (EU) 2024/1689). "
    "Answer the user's question using only the provided sections of the Act. "
    "Cite the sections you rely on by their path (e.g. Article 6(1)). "
    "If the sections do not contain the answer, say so instead of guessing."
)


def _api_key() -> str:
    load_dotenv(ENV_FILE)
    if key := os.environ.get("Gemini_API_Key"):
        return key
    raise RuntimeError("Gemini_API_Key not set in environment or .env")


def _format_docs(docs: List[dict]) -> str:
    return "\n\n".join(f"[{d['path']}]\n{d['text']}" for d in docs)


def generate(docs: List[dict], prompt: str, history: List[dict] | None = None,
             model: str = "gemini-flash-latest") -> str:
    """docs: Retriever results; history: [{"role": "user"|"assistant", "content": str}, ...]."""
    contents = [
        {
            "role": "model" if m["role"] == "assistant" else "user", 
            "parts": [{"text": m["content"]}]
        }
        for m in history or []
    ]
    contents.append(
        {
            "role": "user", 
            "parts": [{"text": f"Sections of the AI Act:\n\n{_format_docs(docs)}\n\nQuestion: {prompt}"}]
        })

    r = requests.post(
        API_URL.format(model=model),
        headers={"x-goog-api-key": _api_key()},
        json={"system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]}, "contents": contents},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]
