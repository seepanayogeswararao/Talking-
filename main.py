"""YOGI AI backend.

A small FastAPI server that keeps your Gemini API key on the server so it never
ends up inside the Android APK.

Environment variables (set them on your hosting service, never in code):
  GEMINI_API_KEY          required  - your Google AI Studio key
  APP_TOKEN               recommended - a long random password the app sends in the X-App-Token header
  GEMINI_MODEL            optional  - defaults to gemini-2.5-flash
  RATE_LIMIT_PER_MINUTE   optional  - requests per client per minute, default 20
"""
import logging
import os
import secrets
import time
from collections import defaultdict, deque
from typing import List

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
APP_TOKEN = os.getenv("APP_TOKEN", "").strip()
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "20"))

logger = logging.getLogger("yogi-ai")
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="YOGI AI backend", docs_url=None, redoc_url=None)

BASE_PROMPT = (
    "You are YOGI AI, a friendly, accurate and polite voice assistant. "
    "Your answers may be read aloud, so write plain conversational text: no tables, no emojis, "
    "and avoid markdown symbols. Keep answers short and clear unless the user asks for detail. "
    "You can help with general knowledge, coding, education and everyday questions. "
    "For code, give a short fenced code block and a brief explanation. "
    "If you are not sure about something, say so instead of guessing."
)

LANGUAGE_PROMPTS = {
    "telugu": "Always reply in simple, natural Telugu (తెలుగు script). Keep technical terms in English where that is clearer.",
    "english": "Always reply in simple, clear English.",
    "auto": "Reply in the same language the user wrote in (Telugu or English). If the user mixes both, prefer Telugu with English technical terms.",
}


class HistoryItem(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    text: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    language: str = Field(default="auto", pattern="^(telugu|english|auto)$")
    history: List[HistoryItem] = Field(default_factory=list, max_length=20)


class ChatResponse(BaseModel):
    answer: str


_client = None
_hits = defaultdict(deque)


def get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


def check_token(x_app_token: str | None) -> None:
    if APP_TOKEN:
        supplied = (x_app_token or "").encode("utf-8")
        if not secrets.compare_digest(supplied, APP_TOKEN.encode("utf-8")):
            raise HTTPException(status_code=401, detail="Invalid app token.")


def check_rate_limit(request: Request) -> None:
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    key = forwarded or (request.client.host if request.client else "unknown")
    now = time.monotonic()
    window = _hits[key]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= RATE_LIMIT_PER_MINUTE:
        raise HTTPException(status_code=429, detail="Too many requests. Please wait a minute and try again.")
    window.append(now)


def build_contents(history: List[HistoryItem], message: str):
    """Gemini expects alternating user/model turns that start with a user turn."""
    turns: list[tuple[str, str]] = []
    for item in history:
        role = "user" if item.role == "user" else "model"
        if not turns and role == "model":
            continue
        if turns and turns[-1][0] == role:
            turns[-1] = (role, turns[-1][1] + "\n" + item.text)
        else:
            turns.append((role, item.text))
    if turns and turns[-1][0] == "user":
        turns[-1] = ("user", turns[-1][1] + "\n" + message)
    else:
        turns.append(("user", message))
    return [types.Content(role=r, parts=[types.Part(text=t)]) for r, t in turns]


@app.get("/")
def root():
    return {"name": "YOGI AI backend", "status": "running"}


@app.get("/api/health")
def health(x_app_token: str | None = Header(default=None)):
    check_token(x_app_token)
    return {"ok": True, "model": GEMINI_MODEL, "gemini_configured": bool(GEMINI_API_KEY)}


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request, x_app_token: str | None = Header(default=None)):
    check_token(x_app_token)
    check_rate_limit(request)

    if not GEMINI_API_KEY:
        raise HTTPException(status_code=503, detail="The server has no GEMINI_API_KEY configured yet.")

    config_args = dict(
        system_instruction=BASE_PROMPT + " " + LANGUAGE_PROMPTS[req.language],
        temperature=0.7,
        max_output_tokens=1024,
    )
    # Gemini 2.5 Flash "thinks" by default and thinking tokens count against max_output_tokens.
    # Turning it off keeps short voice answers fast and avoids empty replies.
    if "2.5-flash" in GEMINI_MODEL:
        config_args["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

    try:
        response = get_client().models.generate_content(
            model=GEMINI_MODEL,
            contents=build_contents(req.history, req.message),
            config=types.GenerateContentConfig(**config_args),
        )
        answer = (response.text or "").strip()
    except genai_errors.APIError as exc:
        code = getattr(exc, "code", None)
        logger.warning("Gemini API error %s: %s", code, exc)
        if code == 429:
            raise HTTPException(
                status_code=429,
                detail="The free AI quota is used up for now. Please try again in a minute (or tomorrow if the daily limit is reached).",
            )
        if code in (400, 401, 403):
            raise HTTPException(
                status_code=502,
                detail="The server's Gemini API key was rejected or is not allowed. Check GEMINI_API_KEY on the server.",
            )
        if code == 404:
            raise HTTPException(
                status_code=502,
                detail=f"The AI model '{GEMINI_MODEL}' is not available. Change GEMINI_MODEL on the server.",
            )
        raise HTTPException(status_code=502, detail="The AI service is temporarily unavailable. Please try again.")
    except Exception:
        logger.exception("Unexpected error while calling Gemini")
        raise HTTPException(status_code=502, detail="Unexpected server error. Please try again.")

    if not answer:
        raise HTTPException(
            status_code=502,
            detail="The AI returned no answer (it may have been blocked). Try rephrasing your question.",
        )
    return ChatResponse(answer=answer)
