"""FastAPI app: JSON API under /api, the frontend served at /."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from backend import config
from backend.api import analysis, audio, generate, playability, projects, sections, timing

app = FastAPI(title="AstroDX autocharter")
app.include_router(projects.router, prefix="/api")
app.include_router(audio.router, prefix="/api")
app.include_router(timing.router, prefix="/api")
app.include_router(analysis.router, prefix="/api")
app.include_router(generate.router, prefix="/api")
app.include_router(sections.router, prefix="/api")
app.include_router(playability.router, prefix="/api")


class NoCacheStatic(StaticFiles):
    """Serve frontend files without browser caching, so edited JS/CSS shows
    up on a normal refresh."""

    async def get_response(self, path, scope):
        r = await super().get_response(path, scope)
        r.headers["Cache-Control"] = "no-store"
        return r


# Watch a chart being played, or play it: /player/?song=<project id>
app.mount("/player", NoCacheStatic(directory=config.ROOT / "player", html=True), name="player")

# Must be mounted last: it catches every path the API doesn't.
app.mount("/", NoCacheStatic(directory=config.ROOT / "frontend", html=True), name="frontend")