from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.api.deps import ActorContext, get_actor_context
from app.errors import RecommendationError

router = APIRouter(prefix="/api/v1/telemetry", tags=["telemetry"])
EventType = Literal["IMPRESSION", "VIEW_PDP", "CLICK", "DWELL", "ADD_TO_CART", "SKIP"]


class TelemetryEventItem(BaseModel):
    event_id: str = Field(..., min_length=4, max_length=128)
    event_type: EventType
    sku_id: str = Field(..., min_length=1, max_length=128)
    product_id: str | None = None
    category_id: str | None = None
    shop_id: str | None = None
    placement: str | None = "HOME"
    request_id: str | None = None
    rank_position: int | None = None
    dwell_time_sec: float | None = None
    occurred_at: str | None = None


class TelemetryBatchRequest(BaseModel):
    events: list[TelemetryEventItem]


@router.post("/events", status_code=202)
async def post_telemetry_events(
    request: Request,
    body: TelemetryBatchRequest,
    actor: ActorContext = Depends(get_actor_context),
) -> JSONResponse:
    if not body.events or len(body.events) > 50:
        raise RecommendationError("RECOMMENDATION_INVALID_TELEMETRY_BATCH", "Batch must contain between 1 and 50 events", 400)

    redis_repo = request.app.state.redis_repo
    rl_key = actor.actor_id or (request.client.host if request.client else "unknown")
    max_rpm = request.app.state.settings.telemetry_rate_limit_per_min
    if not await redis_repo.check_rate_limit(rl_key, max_per_min=max_rpm):
        raise RecommendationError("RECOMMENDATION_RATE_LIMITED", "Telemetry rate limit exceeded", 429)

    accepted = 0
    deduplicated = 0
    for ev in body.events:
        if not await redis_repo.check_and_mark_event(ev.event_id):
            deduplicated += 1
            continue
        accepted += 1
        if actor.actor_id and ev.event_type in ("CLICK", "VIEW_PDP", "DWELL", "ADD_TO_CART"):
            await redis_repo.push_session_event(
                actor.actor_id,
                {
                    "sku_id": ev.sku_id,
                    "product_id": ev.product_id or ev.sku_id,
                    "category_id": ev.category_id or "",
                    "shop_id": ev.shop_id or "",
                    "event_type": ev.event_type,
                    "ts": ev.occurred_at or datetime.now(UTC).isoformat(),
                },
            )
        if ev.event_type in ("CLICK", "ADD_TO_CART"):
            await redis_repo.update_bandit_arm(ev.sku_id, reward=True)
            await redis_repo.add_trending("global", ev.sku_id, score=2.0 if ev.event_type == "ADD_TO_CART" else 1.0)
        elif ev.event_type == "SKIP":
            await redis_repo.update_bandit_arm(ev.sku_id, reward=False)

    return JSONResponse(
        status_code=202,
        content={"data": {"accepted": accepted, "deduplicated": deduplicated}, "meta": {"request_id": actor.request_id}},
    )


@router.post("/identity/stitch")
async def stitch_identity(request: Request, actor: ActorContext = Depends(get_actor_context)) -> dict:
    if not actor.user_id:
        raise RecommendationError("RECOMMENDATION_UNAUTHORIZED", "Authenticated user required (X-User-ID)", 401)
    if not actor.device_id:
        raise RecommendationError("RECOMMENDATION_STITCH_MISSING_IDENTITY", "X-Device-ID header is required", 400)
    merged = await request.app.state.redis_repo.stitch_identity(actor.user_id, actor.device_id)
    return {
        "data": {"user_id": actor.user_id, "device_id": actor.device_id, "merged_session_items": merged, "status": "STITCHED"},
        "meta": {"request_id": actor.request_id},
    }
