from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

router = APIRouter(tags=["health"])


@router.get("/health/live")
async def health_live() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/health/ready")
async def health_ready(request: Request) -> JSONResponse:
    state = request.app.state
    checks: dict[str, str] = {
        "redis": "ok" if getattr(state, "redis_ok", False) else "unavailable",
        "elasticsearch": "ok" if getattr(state, "es_ok", False) else "unavailable",
        "mysql": "ok" if getattr(state, "mysql_ok", False) else "unavailable",
        "onnx_model": "ok" if getattr(state, "onnx_loaded", False) else "fallback",
    }
    all_core_ok = checks["redis"] == "ok" and checks["elasticsearch"] == "ok" and checks["mysql"] == "ok"
    return JSONResponse(
        status_code=200 if all_core_ok else 503,
        content={"status": "ok" if all_core_ok else "degraded", "checks": checks},
    )
