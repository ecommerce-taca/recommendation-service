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


class OnboardingPreferencesRequest(BaseModel):
    category_ids: list[str] = Field(default_factory=list, max_length=5)
    skipped: bool = False


@router.get("/preferences")
async def get_onboarding_preferences(request: Request, actor: ActorContext = Depends(get_actor_context)) -> dict:
    if not actor.user_id:
        raise RecommendationError("RECOMMENDATION_UNAUTHORIZED", "Authenticated user required (X-User-ID)", 401)
    redis_repo = request.app.state.redis_repo
    profile = await redis_repo.get_user_profile(actor.user_id)
    session_events = await redis_repo.get_session_events(actor.actor_id, limit=1) if actor.actor_id else []
    raw_cats = str(profile.get("preferred_categories") or "")
    preferred_categories = [c.strip() for c in raw_cats.split(",") if c.strip()]
    completed = profile.get("onboarding_completed") == "1"
    skipped = profile.get("onboarding_skipped") == "1"
    has_history = len(session_events) > 0
    return {
        "data": {
            "user_id": actor.user_id,
            "onboarding_completed": completed,
            "onboarding_skipped": skipped,
            "preferred_categories": preferred_categories,
            "has_history": has_history,
            "should_prompt": (not completed) and (not skipped) and (not has_history),
        },
        "meta": {"request_id": actor.request_id},
    }


@router.post("/preferences")
async def save_onboarding_preferences(
    request: Request,
    body: OnboardingPreferencesRequest,
    actor: ActorContext = Depends(get_actor_context),
) -> dict:
    if not actor.user_id:
        raise RecommendationError("RECOMMENDATION_UNAUTHORIZED", "Authenticated user required (X-User-ID)", 401)
    cleaned: list[str] = []
    seen: set[str] = set()
    for cid in body.category_ids:
        c = str(cid).strip()
        if c and c not in seen:
            seen.add(c)
            cleaned.append(c)
        if len(cleaned) >= 5:
            break

    is_skipped = bool(body.skipped) or len(cleaned) == 0
    fields = {
        "onboarding_completed": "0" if is_skipped else "1",
        "onboarding_skipped": "1" if is_skipped else "0",
        "preferred_categories": ",".join(cleaned),
        "onboarding_updated_at": datetime.now(UTC).isoformat(),
    }
    await request.app.state.redis_repo.upsert_user_profile(actor.user_id, fields)
    return {
        "data": {
            "user_id": actor.user_id,
            "onboarding_completed": not is_skipped,
            "onboarding_skipped": is_skipped,
            "preferred_categories": cleaned,
            "status": "SKIPPED" if is_skipped else "SAVED",
        },
        "meta": {"request_id": actor.request_id},
    }
