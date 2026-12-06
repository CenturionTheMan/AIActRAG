"""Prompt building and LLM call for answering with retrieved sections."""
import os
from pathlib import Path
from typing import List

import requests
from dotenv import load_dotenv

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# Tried in order; lite models answer in ~1 s, full Flash takes 15 s+ and is often overloaded on the free tier
MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-flash-lite-latest")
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
             models: tuple = MODELS) -> str:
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

    body = {"system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]}, "contents": contents}
    for model in models:
        try:
            r = requests.post(API_URL.format(model=model), headers={"x-goog-api-key": _api_key()}, json=body, timeout=30)
        except requests.Timeout:
            continue
        if r.status_code in (429, 503):  # rate limited or overloaded: try the next model
            continue
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    raise RuntimeError(f"All Gemini models busy or timed out: {models}")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make backend/ importable when run as a plain script
    from rag.retriever import Retriever

    retriever = Retriever(Path(__file__).resolve().parents[2] / "data/ai_act.db",
                          query_prompt="Represent this sentence for searching relevant passages: ")
    history = []
    for question in ["Which AI practices are prohibited?", "What are the penalties for breaking those rules?"]:
        docs = retriever.find_documents_dense(question)
        answer = generate(docs, question, history)
        print(f"Q: {question}\nSections: {[d['path'] for d in docs]}\nA: {answer}\n")
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
