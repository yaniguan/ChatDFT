"""Minimal FastAPI health endpoint (expanded with workflow endpoints in Stage 4)."""

from fastapi import FastAPI

app = FastAPI(title="ChatDFT API", version="2.0.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": "2.0.0"}
