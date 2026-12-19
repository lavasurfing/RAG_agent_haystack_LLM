from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag_agent.indexing import SUPPORTED_SUFFIXES
from rag_agent.service import service

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="RAG Agent", version="0.1.0")


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    agent: bool = False


def _session_id(x_session_id: str | None) -> str:
    return (x_session_id or "default").strip() or "default"


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.get("/api/status")
def api_status() -> dict:
    return service.status()


@app.post("/api/ingest")
def api_ingest() -> dict:
    try:
        return service.reindex()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/upload")
async def api_upload(files: list[UploadFile] = File(...)) -> dict:
    if os.getenv("DISABLE_UPLOADS", "").lower() in {"1", "true", "yes"}:
        raise HTTPException(status_code=403, detail="Uploads are disabled on this instance.")
    settings = service.settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for upload in files:
        name = Path(upload.filename or "").name
        suffix = Path(name).suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {name}. Use .md, .txt, or .pdf",
            )
        dest = settings.data_dir / name
        dest.write_bytes(await upload.read())
        saved.append(name)
    try:
        result = service.reindex()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    result["uploaded"] = saved
    return result


@app.post("/api/chat")
def api_chat(body: ChatRequest, x_session_id: str | None = Header(default=None)) -> dict:
    try:
        return service.ask(body.question.strip(), _session_id(x_session_id), agent=body.agent)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/reset")
def api_reset(x_session_id: str | None = Header(default=None)) -> dict:
    service.clear_session(_session_id(x_session_id))
    return {"ok": True}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
