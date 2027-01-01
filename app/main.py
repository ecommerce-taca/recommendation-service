from __future__ import annotations

from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.api.health import router as health_router
from app.config import Settings, get_settings
from app.errors import RecommendationError, recommendation_error_handler


def create_app(settings: Settings | None = None, skip_lifespan_connect: bool = False) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = cfg
        app.state.redis_ok = False
        app.state.es_ok = False
        app.state.mysql_ok = False
        app.state.onnx_loaded = False
        yield

    app = FastAPI(
        title="Taca Recommendation Service",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.redis_ok = False
    app.state.es_ok = False
    app.state.mysql_ok = False
    app.state.onnx_loaded = False

    app.add_exception_handler(RecommendationError, recommendation_error_handler)
    app.include_router(health_router)
    return app


app = create_app()
