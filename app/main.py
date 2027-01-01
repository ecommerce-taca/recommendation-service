from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.health import router as health_router
from app.api.v1.admin import router as admin_router
from app.api.v1.recommendations import router as rec_router
from app.api.v1.telemetry import router as telemetry_router
from app.config import Settings, get_settings
from app.errors import RecommendationError, recommendation_error_handler
from app.ml.model_loader import OnnxRankerHolder
from app.pipeline.orchestrator import RecommendationOrchestrator
from app.storage.control_plane_repo import (
    InMemoryControlPlaneRepo,
    MySQLControlPlaneRepo,
)
from app.storage.es_repo import ElasticsearchRepo
from app.storage.redis_repo import RedisRepo


def create_app(
    settings: Settings | None = None,
    skip_lifespan_connect: bool = False,
    redis_repo_override: RedisRepo | None = None,
    es_repo_override: Any | None = None,
    control_plane_override: Any | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    ranker = OnnxRankerHolder()

    def _wire_state(app: FastAPI, r_repo: RedisRepo | None, e_repo: Any | None, cp_repo: Any) -> None:
        app.state.settings = cfg
        app.state.ranker = ranker
        app.state.redis_repo = r_repo
        app.state.es_repo = e_repo
        app.state.control_plane = cp_repo
        if r_repo is not None:
            app.state.orchestrator = RecommendationOrchestrator(
                redis_repo=r_repo,
                es_repo=e_repo,
                control_plane=cp_repo,
                ranker=ranker,
            )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if skip_lifespan_connect:
            yield
            return

        import redis.asyncio as aioredis
        from elasticsearch import AsyncElasticsearch

        redis_client = aioredis.from_url(cfg.redis_url, decode_responses=True)
        r_repo = redis_repo_override or RedisRepo(redis_client)

        es_client = AsyncElasticsearch(hosts=[cfg.elasticsearch_url])
        e_repo = es_repo_override or ElasticsearchRepo(es_client, cfg.elasticsearch_index)

        cp_repo: Any = control_plane_override
        if cp_repo is None:
            try:
                mysql_repo = MySQLControlPlaneRepo(cfg.mysql_dsn)
                if await mysql_repo.ping():
                    cp_repo = mysql_repo
                else:
                    cp_repo = InMemoryControlPlaneRepo()
            except Exception:
                cp_repo = InMemoryControlPlaneRepo()

        loaded_onnx = ranker.load_local("GLOBAL", "lgbm_colab_v1", cfg.local_onnx_path)
        app.state.redis_ok = await r_repo.ping()
        app.state.es_ok = await e_repo.ping()
        app.state.mysql_ok = await cp_repo.ping()
        app.state.onnx_loaded = loaded_onnx
        if app.state.es_ok:
            try:
                await e_repo.ensure_index()
            except Exception:
                pass
        _wire_state(app, r_repo, e_repo, cp_repo)
        yield
        await redis_client.aclose()
        await es_client.close()
        if hasattr(cp_repo, "close"):
            await cp_repo.close()

    app = FastAPI(title="Taca Recommendation Service", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = cfg
    app.state.redis_ok = bool(redis_repo_override)
    app.state.es_ok = bool(es_repo_override)
    app.state.mysql_ok = bool(control_plane_override)
    app.state.onnx_loaded = ranker.load_local("GLOBAL", "lgbm_colab_v1", cfg.local_onnx_path)
    _wire_state(
        app,
        redis_repo_override,
        es_repo_override,
        control_plane_override or InMemoryControlPlaneRepo(),
    )

    app.add_exception_handler(RecommendationError, recommendation_error_handler)
    app.include_router(health_router)
    app.include_router(rec_router)
    app.include_router(telemetry_router)
    app.include_router(admin_router)
    return app


app = create_app()
