"""FastAPI server for the Campus AI voice assistant.

Serves the single-page frontend in web/ and a small JSON API that wraps
voice_engine: text chat, voice capture, teaching, and status.
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import voice_engine as engine

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
MEDIA_DIR = Path("/tmp/campus_media")
MEDIA_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Campus AI", docs_url=None, redoc_url=None)


class ChatIn(BaseModel):
    text: str
    voice: str = "Female"


class TeachIn(BaseModel):
    question: str
    answer: str


def _speak(reply: dict, gender: str) -> str:
    """Render the reply to MP3 and return the URL the browser can play."""
    name = f"{uuid.uuid4().hex}.mp3"
    path = MEDIA_DIR / name
    engine.synthesize_speech(reply["reply_text"], reply["language"], str(path), gender=gender)
    return f"/media/{name}"


@app.post("/api/chat")
def chat(payload: ChatIn):
    text = (payload.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty message.")

    started = time.perf_counter()
    try:
        reply = engine.answer_text(text)
        audio_url = _speak(reply, engine.normalize_gender(payload.voice))
    except engine.EngineError as exc:
        return JSONResponse(status_code=502, content={"error": str(exc)})

    return {
        "reply": reply["reply_text"],
        "language": reply["language"],
        "source": reply.get("source_note", ""),
        "audio_url": audio_url,
        "latency": round(time.perf_counter() - started, 2),
    }


@app.post("/api/voice")
async def voice(audio: UploadFile = File(...), voice: str = Form("Female")):
    data = await audio.read()
    if not data:
        return JSONResponse(status_code=400, content={"error": "The recording was empty."})

    started = time.perf_counter()
    try:
        transcript = engine.transcribe_audio(data, audio.filename or "recording.webm")
        reply = engine.answer_text(transcript)
        audio_url = _speak(reply, engine.normalize_gender(voice))
    except engine.NoSpeechError as exc:
        return JSONResponse(status_code=422, content={"error": str(exc)})
    except engine.EngineError as exc:
        return JSONResponse(status_code=502, content={"error": str(exc)})

    return {
        "transcript": transcript,
        "reply": reply["reply_text"],
        "language": reply["language"],
        "source": reply.get("source_note", ""),
        "audio_url": audio_url,
        "latency": round(time.perf_counter() - started, 2),
    }


@app.post("/api/teach")
def teach(payload: TeachIn):
    question = (payload.question or "").strip()
    answer = (payload.answer or "").strip()
    if not question or not answer:
        return JSONResponse(status_code=400, content={"error": "Both fields are required."})
    engine.append_memory(question, answer)
    return {"ok": True}


@app.get("/api/status")
def status():
    state = engine.status()
    return {
        "mode": state["mode"],
        "notes": state["note_count"],
        "turns": len(engine.load_conversation()),
        "model": state.get("llm_model", ""),
        "stt": engine.stt_backend(),
    }


@app.post("/api/reset")
def reset():
    engine.clear_conversation()
    return {"ok": True}


@app.get("/media/{name}")
def media(name: str):
    path = MEDIA_DIR / Path(name).name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(path, media_type="audio/mpeg")


@app.middleware("http")
async def no_store_static(request, call_next):
    """Serve the shell and its scripts fresh, so edits show without a hard reload."""
    response = await call_next(request)
    if request.url.path in {"/", "/app.js", "/orb.js", "/styles.css"}:
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
@app.head("/")
def index():
    return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-store"})


app.mount("/", StaticFiles(directory=WEB_DIR), name="web")


if __name__ == "__main__":
    import os

    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "12000")))
