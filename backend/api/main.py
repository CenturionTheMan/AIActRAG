import asyncio
import json
import logging
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from typing import Literal
import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from rag.retriever import Retriever, to_sections
from rag.generator import generate, rewrite_query

retriever = Retriever(Path(__file__).resolve().parents[2] / "data/ai_act.db", query_prompt="Represent this sentence for searching relevant passages: ")

app = FastAPI()

IP_DAILY_LIMIT = 10  # questions per IP per day
# Gemini free tier: ~500 requests/day per model; a question usually makes 1 call (more only when models are busy, see generator.ANSWER_MODELS)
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
    model_config = ConfigDict(str_strip_whitespace=True)  # a blank prompt fails min_length instead of costing a question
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
    """
    Server-sent events: {"status": str, "warn": bool} while working, then one {"answer", "docs"} or {"error", "docs"}
    (docs found before Gemini failed, so the user still gets the passages; empty if search itself failed).
    Quota and validation errors stay plain HTTP errors, raised before the stream starts.
    """
    ip = request.client.host
    _check_quota(ip)
    loop = asyncio.get_running_loop()
    events = asyncio.Queue()

    def status(text: str, warn: bool = False):  # called from worker threads too
        loop.call_soon_threadsafe(events.put_nowait, {"status": text, "warn": warn})

    def model_status(doing: str):
        return lambda model, problem: status(f"{model} {problem}" if problem else f"{doing} ({model})", warn=bool(problem))

    async def work():
        history = [m.model_dump() for m in req.history]
        log = logging.getLogger("uvicorn.error")
        docs = []
        try:
            query = req.prompt
            if history:
                status("Rephrasing your follow-up question")
                query = await run_in_threadpool(rewrite_query, req.prompt, history, on_status=model_status("Rephrasing your follow-up question"))
            status("Searching the AI Act")
            candidates = await run_in_threadpool(retriever.get_documents_hybrid, query, 80)
            status("Reranking passages")
            docs = to_sections(await run_in_threadpool(retriever.rerank, query, candidates, req.top_k))
            answer = await run_in_threadpool(generate, docs, req.prompt, history, on_status=model_status("Writing the answer"))
            result = {"answer": answer, "docs": docs}
        except Exception as e:
            _questions[ip] -= 1  # no answer, so the question doesn't count
            if isinstance(e, RuntimeError):  # all models busy or API key missing
                log.error("Gemini unavailable: %s", e)
                result = {"error": "The AI service is overloaded right now, please try again in a few minutes"}
            elif isinstance(e, (requests.RequestException, KeyError, IndexError)):  # Gemini error response, or reply blocked/empty
                log.error("Gemini request failed: %r", e)  # details stay in server logs
                result = {"error": "The AI service failed to answer, please try again later"}
            else:
                log.exception("ask_llm failed")
                result = {"error": "Something went wrong, please try again"}
            result["docs"] = docs
        events.put_nowait(result)

    task = asyncio.create_task(work())  # keeps running if the client disconnects, so the quota stays consistent

    async def stream():
        while True:
            event = await events.get()
            yield f"data: {json.dumps(event)}\n\n"
            if "status" not in event:
                break

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


# Must stay last: "/" matches every path, so routes added after it would never be reached
# check_dir=False lets the API start before the first `npm run build` (pages just 404 until then)
app.mount("/", StaticFiles(directory=Path(__file__).resolve().parents[2] / "frontend/dist", html=True, check_dir=False))
