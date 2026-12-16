"""Placeholder HTTP service.

Nothing here is belt yet. It exists so the image build and the Skaffold dev
loop work before the real API is written; see the design notes in Notion
(Homelab > belt: design notes) for what replaces it.
"""

from importlib.metadata import version

from fastapi import FastAPI

app = FastAPI(title="belt", version=version("belt"))


@app.get("/healthz")
def healthz() -> dict[str, str]:
    """Liveness and readiness probe target."""
    return {"status": "ok"}


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "belt", "version": app.version}
