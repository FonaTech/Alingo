from __future__ import annotations

from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .api import router
from .config import get_settings
from .db import SessionLocal, init_db
from .realtime import realtime_manager
from .services.meeting_imports import meeting_imports
from .services.providers import provider_service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await init_db()
    async with SessionLocal() as db:
        await provider_service.ensure_ollama(db)
        await db.commit()
    await meeting_imports.resume()
    try:
        yield
    finally:
        await meeting_imports.stop()


settings = get_settings()
app = FastAPI(
    title="Alingo",
    version=__version__,
    description="Local-first realtime voice agent",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)


@app.websocket("/api/v1/realtime/{conversation_id}")
async def realtime(websocket: WebSocket, conversation_id: str) -> None:
    await realtime_manager.connect(websocket, conversation_id)


frontend = settings.frontend_dist.resolve()
if frontend.exists():
    assets = frontend / "assets"
    if assets.exists():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    async def spa(path: str):
        requested = (frontend / path).resolve()
        if requested.is_relative_to(frontend) and requested.is_file():
            return FileResponse(requested)
        return FileResponse(frontend / "index.html")


def run() -> None:
    uvicorn.run(
        "alingo.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.env == "development",
    )


if __name__ == "__main__":
    run()
