import logging
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from typing import Literal
import requests
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from rag.retriever import Retriever, to_sections
from rag.generator import generate, rewrite_query

retriever = Retriever(Path(__file__).resolve().parents[2] / "data/ai_act.db", query_prompt="Represent this sentence for searching relevant passages: ")

app = FastAPI()

IP_DAILY_LIMIT = 10  # questions per IP per day
# Gemini free tier: 500 requests/day per model; a question makes at most 1 call to each model (fallback model only on 429/503)
GLOBAL_DAILY_LIMIT = 450
# shortcut: in-memory, single process only, resets on restart; behind a reverse proxy run uvicorn with --proxy-headers so client.host is the real IP
_day, _questions = None, Counter()


def _roll_day():
    global _day
    today = datetime.now(ZoneInfo("America/Los_Angeles")).date()  # Gemini quotas reset at midnight Pacific
    if today != _day:
        _day = today
        _questions.clear()


def _check_quota(ip: str):
    _roll_day()
    if _questions.total() >= GLOBAL_DAILY_LIMIT:
        raise HTTPException(429, "Daily demo limit reached, try again tomorrow")
    if _questions[ip] >= IP_DAILY_LIMIT:
        raise HTTPException(429, f"You have used your {IP_DAILY_LIMIT} questions for today, try again tomorrow")
    _questions[ip] += 1


class Message(BaseModel):
    role: Literal["user", "model"]
    message: str = Field(max_length=4000)


class AskRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    history: list[Message] = Field(default=[], max_length=20)
    top_k: int = Field(5, ge=1, le=20)


@app.get("/quota")
async def quota(request: Request):
    _roll_day()
    return {"user_used": _questions[request.client.host], "user_max": IP_DAILY_LIMIT,
            "global_used": _questions.total(), "global_max": GLOBAL_DAILY_LIMIT}

@app.post("/ask_llm")
async def ask_llm(req: AskRequest, request: Request):
    _check_quota(request.client.host)
    history = [m.model_dump() for m in req.history]
    query = await run_in_threadpool(rewrite_query, req.prompt, history)
    chunks = await run_in_threadpool(retriever.get_documents_reranked, query, req.top_k)
    docs = to_sections(chunks)
    try:
        answer = await run_in_threadpool(generate, docs, req.prompt, history)
    except RuntimeError as e:  # all models busy or API key missing
        _questions[request.client.host] -= 1  # no answer, so the question doesn't count
        raise HTTPException(503, str(e))
    except (requests.RequestException, KeyError) as e:  # Gemini error response, or reply blocked (no content)
        _questions[request.client.host] -= 1
        logging.getLogger("uvicorn.error").error("Gemini request failed: %r", e)  # details stay in server logs
        raise HTTPException(502, "The AI service failed to answer, please try again later")
    return {"answer": answer, "docs": docs}


# Must stay last: "/" matches every path, so routes added after it would never be reached
# check_dir=False lets the API start before the first `npm run build` (pages just 404 until then)
app.mount("/", StaticFiles(directory=Path(__file__).resolve().parents[2] / "frontend/dist", html=True, check_dir=False))
