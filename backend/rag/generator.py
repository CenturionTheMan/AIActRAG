"""Prompt building and LLM call for answering with retrieved sections."""
import logging
import os
import time
from pathlib import Path
from typing import Callable, List

import requests
from dotenv import load_dotenv

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# Free-tier models only (Pro returns 429 on the free tier; 2.5 models are retired, 404), best first.
# Each has its own free daily quota, and any of them can be overloaded or take 30 s+ at peak times, hence the long chain.
# 3.7/3.8 Flash also work but take 1-3 min per answer.
ANSWER_MODELS = ("gemini-3.5-flash", "gemini-3-flash-preview", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite")
REWRITE_MODELS = ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite")
# Seconds; rewrite + answer stay under Cloudflare's 100 s proxy timeout
MODEL_TIMEOUT = 15
ANSWER_BUDGET = 75
REWRITE_BUDGET = 15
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


# on_status(model, problem): called before each model attempt (problem None) and after it fails (problem says why)
OnStatus = Callable[[str, str | None], None]


def generate(docs: List[dict], prompt: str, history: List[dict] | None = None,
             models: tuple = ANSWER_MODELS, on_status: OnStatus | None = None) -> str:
    """docs: Retriever results; history: [{"role": "user"|"model", "message": str}, ...]."""
    question = f"Sections of the AI Act:\n\n{_format_docs(docs)}\n\nQuestion: {prompt}"
    return _call_gemini(SYSTEM_PROMPT, [*(history or []), {"role": "user", "message": question}], models, ANSWER_BUDGET, on_status)


def rewrite_query(prompt: str, history: List[dict] | None = None, models: tuple = REWRITE_MODELS,
                  on_status: OnStatus | None = None) -> str:
    """Turn a follow-up question into a standalone one for retrieval; returns prompt unchanged if there is no history or the call fails."""
    if not history:
        return prompt
    # last 3 exchanges, long answers cut: enough to resolve references, keeps the call fast
    transcript = "\n".join(f"{m['role']}: {m['message'][:500]}" for m in history[-6:])
    messages = [{"role": "user", "message": f"Conversation:\n{transcript}\n\nLatest question: {prompt}"}]
    try:
        return _call_gemini(REWRITE_PROMPT, messages, models, REWRITE_BUDGET, on_status).strip() or prompt
    except (RuntimeError, requests.RequestException, KeyError, IndexError):
        return prompt


def _call_gemini(system: str, messages: List[dict], models: tuple, budget: float, on_status: OnStatus | None = None) -> str:
    """
    messages: [{"role": "user"|"model", "message": str}, ...]; tries models in order until one answers or budget seconds pass.
    """
    contents = [{"role": m["role"], "parts": [{"text": m["message"]}]} for m in messages]
    body = {"system_instruction": {"parts": [{"text": system}]}, "contents": contents}
    deadline = time.monotonic() + budget
    log = logging.getLogger("uvicorn.error")
    on_status = on_status or (lambda model, problem: None)
    for model in models:
        left = deadline - time.monotonic()
        if left < 3:  # too little time for any model to answer
            break
        on_status(model, None)
        try:
            r = requests.post(API_URL.format(model=model), headers={"x-goog-api-key": _api_key()}, json=body,
                              timeout=min(MODEL_TIMEOUT, left))
        except requests.Timeout:
            log.warning("Gemini %s timed out, trying the next model", model)
            on_status(model, "timed out")
            continue
        if r.status_code in (404, 429, 503):  # retired, rate limited or overloaded: try the next model
            log.warning("Gemini %s returned %s, trying the next model", model, r.status_code)
            on_status(model, {404: "is not available", 429: "hit its rate limit", 503: "is overloaded"}[r.status_code])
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
