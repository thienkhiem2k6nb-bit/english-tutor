"""FastAPI server. Run:  .venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000

History is kept in SQLite (SESSION_DB), so it survives a restart and ``--workers N``
works. Every worker loads its own copy of the models.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from tutor.pipeline import TutorPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("tutor.api")
INDEX = Path(__file__).parent / "tutor" / "index.html"


class ChatRequest(BaseModel):
    message: str = Field(max_length=1000)
    session_id: str | None = Field(default=None, max_length=64)

    @field_validator("message")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("message must not be blank")
        return v


def create_app(factory=TutorPipeline) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # One pipeline per worker: models are loaded once, before the first request.
        app.state.pipeline = await asyncio.to_thread(factory)
        yield

    app = FastAPI(title="Bilingual English Tutor", lifespan=lifespan)

    @app.get("/")
    async def index():
        return FileResponse(INDEX)

    @app.get("/api/health")
    async def health(request: Request):
        p = request.app.state.pipeline
        return {"status": "ok",
                "gec_device": getattr(getattr(p.corrector, "lm", None), "device", None),
                "chat_device": getattr(getattr(p.dialogue, "lm", None), "device", None),
                "dialogue_mode": p.cfg.dialogue_mode}

    @app.post("/api/chat")
    async def chat(req: ChatRequest, request: Request):
        session_id = req.session_id or uuid.uuid4().hex
        try:
            return await request.app.state.pipeline.run_turn(session_id, req.message)
        except Exception as exc:
            logger.exception("Turn failed")
            raise HTTPException(500, f"Inference failed: {type(exc).__name__}") from exc

    @app.delete("/api/session/{session_id}")
    async def reset(session_id: str, request: Request):
        await asyncio.to_thread(request.app.state.pipeline.reset, session_id)
        return {"status": "reset"}

    return app


app = create_app()
