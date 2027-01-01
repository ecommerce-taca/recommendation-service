from __future__ import annotations

from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse


class RecommendationError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details or {}


def error_response(
    code: str,
    message: str,
    status_code: int,
    trace_id: str,
    details: dict[str, Any] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "details": details or {},
                "trace_id": trace_id,
            }
        },
    )


async def recommendation_error_handler(request: Request, exc: RecommendationError) -> JSONResponse:
    trace_id = getattr(request.state, "request_id", request.headers.get("X-Request-ID", "unknown"))
    return error_response(exc.code, exc.message, exc.status_code, trace_id, exc.details)
