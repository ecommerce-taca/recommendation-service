from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request

from app.api.deps import ActorContext, get_actor_context
from app.errors import RecommendationError

router = APIRouter(prefix="/api/v1", tags=["recommendations"])
VALID_PLACEMENTS = {"HOME", "PDP", "CART"}


@router.get("/recommendations")
async def get_recommendations(
    request: Request,
    placement: str = Query(..., description="HOME, PDP, or CART"),
    seed_sku: str | None = Query(default=None),
    cart_skus: str | None = Query(default=None),
    category_id: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=50),
    offset: int = Query(default=0, ge=0),
    actor: ActorContext = Depends(get_actor_context),
) -> dict:
    pl = placement.strip().upper()
    if pl not in VALID_PLACEMENTS:
        raise RecommendationError("RECOMMENDATION_INVALID_PLACEMENT", f"Invalid placement '{placement}'. Must be one of HOME, PDP, CART.", 400)
    if pl == "PDP" and not (seed_sku and seed_sku.strip()):
        raise RecommendationError("RECOMMENDATION_MISSING_SEED_SKU", "seed_sku is required when placement=PDP", 400)
    parsed_cart = [s.strip() for s in (cart_skus or "").split(",") if s.strip()]
    orch = request.app.state.orchestrator
    res = await orch.recommend(
        placement=pl,
        actor_id=actor.actor_id,
        user_id=actor.user_id,
        seed_sku=seed_sku.strip() if seed_sku else None,
        cart_skus=parsed_cart,
        category_id=category_id.strip() if category_id else None,
        limit=limit,
        offset=offset,
    )
    res["meta"]["request_id"] = actor.request_id
    return res
