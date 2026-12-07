"""Prompt building and LLM call for answering with retrieved sections."""
import os
from pathlib import Path
from typing import List

import requests
from dotenv import load_dotenv

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# Free-tier models only (Pro returns 429 on the free tier); 3.7/3.8 Flash also work but take 1-3 min per answer
SMALL_MODEL = "gemini-3.1-flash-lite"
MEDIUM_MODEL = "gemini-3.5-flash"
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"

SYSTEM_PROMPT = (
    "You are an expert on the EU AI Act (Regulation (EU) 2024/1689). "
    "Answer the user's question using only the provided sections of the Act. "
    "Cite the sections you rely on by their path (e.g. Article 6(1)). "
    "If the sections do not contain the answer, say so instead of guessing."
)

REWRITE_PROMPT = (
    "Rewrite the user's latest question about the EU AI Act as a standalone question "
    "that can be understood without the conversation: replace pronouns and references "
    "like 'those rules' or 'it' with what they refer to. If it is already standalone, "
    "return it unchanged. Reply with the question only."
)


def _api_key() -> str:
    load_dotenv(ENV_FILE)
    # docker --env-file keeps quotes that python-dotenv would strip
    if key := os.environ.get("Gemini_API_Key", "").strip().strip("'\""):
        return key
    raise RuntimeError("Gemini_API_Key not set in environment or .env")


def _format_docs(docs: List[dict]) -> str:
    return "\n\n".join(f"[{d['path']}]\n{d['text']}" for d in docs)


def generate(docs: List[dict], prompt: str, history: List[dict] | None = None,
             models: tuple = (MEDIUM_MODEL, SMALL_MODEL)) -> str:
    """docs: Retriever results; history: [{"role": "user"|"model", "message": str}, ...]."""
    question = f"Sections of the AI Act:\n\n{_format_docs(docs)}\n\nQuestion: {prompt}"
    return _call_gemini(SYSTEM_PROMPT, [*(history or []), {"role": "user", "message": question}], models)


def rewrite_query(prompt: str, history: List[dict] | None = None, models: tuple = (SMALL_MODEL,)) -> str:
    """Turn a follow-up question into a standalone one for retrieval; returns prompt unchanged if there is no history or the call fails."""
    if not history:
        return prompt
    # last 3 exchanges, long answers cut: enough to resolve references, keeps the call fast
    transcript = "\n".join(f"{m['role']}: {m['message'][:500]}" for m in history[-6:])
    messages = [{"role": "user", "message": f"Conversation:\n{transcript}\n\nLatest question: {prompt}"}]
    try:
        return _call_gemini(REWRITE_PROMPT, messages, models).strip() or prompt
    except (RuntimeError, requests.RequestException, KeyError):
        return prompt 


def _call_gemini(system: str, messages: List[dict], models: tuple) -> str:
    """messages: [{"role": "user"|"model", "message": str}, ...]."""
    contents = [{"role": m["role"], "parts": [{"text": m["message"]}]} for m in messages]
    body = {"system_instruction": {"parts": [{"text": system}]}, "contents": contents}
    for model in models:
        try:
            r = requests.post(API_URL.format(model=model), headers={"x-goog-api-key": _api_key()}, json=body, timeout=30)
        except requests.Timeout:
            continue
        if r.status_code in (429, 503):  # rate limited or overloaded: try the next model
            continue
        if not r.ok:  # keep Gemini's reason, raise_for_status() drops the body
            raise requests.HTTPError(f"{r.status_code} from {model}: {r.text[:500]}", response=r)
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    raise RuntimeError(f"All Gemini models busy or timed out: {models}")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make backend/ importable when run as a plain script
    from rag.retriever import Retriever, to_sections

    retriever = Retriever(Path(__file__).resolve().parents[2] / "data/ai_act.db",
                          query_prompt="Represent this sentence for searching relevant passages: ")
    history = []
    for question in ["Which AI practices are prohibited?", "What are the penalties for breaking those rules?"]:
        query = rewrite_query(question, history)
        docs = to_sections(retriever.get_documents_reranked(query))
        answer = generate(docs, question, history)
        print(f"Q: {question}\nSearch query: {query}\nSections: {[d['path'] for d in docs]}\nA: {answer}\n")
        history += [{"role": "user", "message": question}, {"role": "model", "message": answer}]
