from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from app.api.deps import ActorContext, get_actor_context, require_admin
from app.errors import RecommendationError

router = APIRouter(prefix="/api/v1/admin/recommendations", tags=["admin-recommendations"])
VALID_PLACEMENTS = {"HOME", "PDP", "CART"}


class PolicyUpdateRequest(BaseModel):
    max_per_shop: int = Field(..., ge=1, le=20)
    max_per_category: int = Field(..., ge=1, le=50)
    bandit_explore_ratio: float = Field(..., ge=0.0, le=0.5)
    min_stock_threshold: int = Field(..., ge=0, le=1000)
    enable_uplift_voucher: bool = True


class ExperimentCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    placement: str
    control_model_id: str
    treatment_model_id: str
    traffic_split_pct: int = Field(default=10, ge=0, le=100)


class ExperimentPatchRequest(BaseModel):
    traffic_split_pct: int | None = Field(default=None, ge=0, le=100)
    status: str | None = None


@router.get("/models")
async def list_models(request: Request, actor: ActorContext = Depends(get_actor_context)) -> dict:
    require_admin(actor, ("SUPER_ADMIN", "CATALOG_ADMIN"))
    models = await request.app.state.control_plane.list_models()
    return {"data": {"items": models}, "meta": {"request_id": actor.request_id}}


@router.post("/models/{model_id}/promote")
async def promote_model(model_id: str, request: Request, actor: ActorContext = Depends(get_actor_context)) -> dict:
    require_admin(actor, ("SUPER_ADMIN",))
    updated = await request.app.state.control_plane.promote_model(model_id)
    if not updated:
        raise RecommendationError("RECOMMENDATION_MODEL_NOT_FOUND", f"Model {model_id} not found", 404)
    return {"data": updated, "meta": {"request_id": actor.request_id}}


@router.post("/models/{model_id}/rollback")
async def rollback_model(model_id: str, request: Request, actor: ActorContext = Depends(get_actor_context)) -> dict:
    require_admin(actor, ("SUPER_ADMIN",))
    updated = await request.app.state.control_plane.rollback_model(model_id)
    if not updated:
        raise RecommendationError("RECOMMENDATION_MODEL_NOT_FOUND", f"Model {model_id} not found", 404)
    return {"data": updated, "meta": {"request_id": actor.request_id}}


@router.get("/experiments")
async def list_experiments(request: Request, actor: ActorContext = Depends(get_actor_context)) -> dict:
    require_admin(actor, ("SUPER_ADMIN", "CATALOG_ADMIN"))
    exps = await request.app.state.control_plane.list_experiments()
    return {"data": {"items": exps}, "meta": {"request_id": actor.request_id}}


@router.post("/experiments", status_code=201)
async def create_experiment(body: ExperimentCreateRequest, request: Request, actor: ActorContext = Depends(get_actor_context)) -> dict:
    require_admin(actor, ("SUPER_ADMIN",))
    pl = body.placement.strip().upper()
    if pl not in VALID_PLACEMENTS:
        raise RecommendationError("RECOMMENDATION_INVALID_PLACEMENT", f"Invalid placement '{body.placement}'", 400)
    existing = await request.app.state.control_plane.get_running_experiment(pl)
    if existing:
        raise RecommendationError("RECOMMENDATION_EXPERIMENT_CONFLICT", f"Running experiment already exists on {pl}", 409)
    created = await request.app.state.control_plane.create_experiment(body.model_dump())
    return {"data": created, "meta": {"request_id": actor.request_id}}


@router.patch("/experiments/{experiment_id}")
async def patch_experiment(experiment_id: str, body: ExperimentPatchRequest, request: Request, actor: ActorContext = Depends(get_actor_context)) -> dict:
    require_admin(actor, ("SUPER_ADMIN",))
    updated = await request.app.state.control_plane.update_experiment(experiment_id, body.model_dump(exclude_none=True))
    if not updated:
        raise RecommendationError("RECOMMENDATION_MODEL_NOT_FOUND", f"Experiment {experiment_id} not found", 404)
    return {"data": updated, "meta": {"request_id": actor.request_id}}


@router.get("/policies")
async def list_policies(request: Request, actor: ActorContext = Depends(get_actor_context)) -> dict:
    require_admin(actor, ("SUPER_ADMIN", "CATALOG_ADMIN"))
    policies = await request.app.state.control_plane.list_policies()
    return {"data": {"items": policies}, "meta": {"request_id": actor.request_id}}


@router.put("/policies/{placement}")
async def update_policy(placement: str, body: PolicyUpdateRequest, request: Request, actor: ActorContext = Depends(get_actor_context)) -> dict:
    require_admin(actor, ("SUPER_ADMIN",))
    pl = placement.strip().upper()
    if pl not in VALID_PLACEMENTS:
        raise RecommendationError("RECOMMENDATION_INVALID_PLACEMENT", f"Invalid placement '{placement}'", 400)
    updated = await request.app.state.control_plane.upsert_policy(pl, body.model_dump(), updated_by=actor.user_id or "admin")
    if request.app.state.redis_repo is not None:
        await request.app.state.redis_repo.set_cached_policy(pl, updated)
    return {"data": updated, "meta": {"request_id": actor.request_id}}
