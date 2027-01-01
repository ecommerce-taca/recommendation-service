from __future__ import annotations

import uuid
from dataclasses import dataclass

from fastapi import Header, Request

from app.errors import RecommendationError


@dataclass(frozen=True)
class ActorContext:
    user_id: str | None
    device_id: str | None
    roles: tuple[str, ...]
    request_id: str

    @property
    def actor_id(self) -> str | None:
        if self.user_id:
            return f"user:{self.user_id}"
        if self.device_id:
            return f"anon:{self.device_id}"
        return None


def get_actor_context(
    request: Request,
    x_user_id: str | None = Header(default=None, alias="X-User-ID"),
    x_device_id: str | None = Header(default=None, alias="X-Device-ID"),
    x_user_roles: str | None = Header(default=None, alias="X-User-Roles"),
    x_request_id: str | None = Header(default=None, alias="X-Request-ID"),
) -> ActorContext:
    req_id = x_request_id or f"req_{uuid.uuid4().hex[:20]}"
    request.state.request_id = req_id
    roles = tuple(r.strip().upper() for r in (x_user_roles or "").split(",") if r.strip())
    return ActorContext(
        user_id=x_user_id.strip() if x_user_id and x_user_id.strip() else None,
        device_id=x_device_id.strip() if x_device_id and x_device_id.strip() else None,
        roles=roles,
        request_id=req_id,
    )


def require_admin(actor: ActorContext, allowed_roles: tuple[str, ...] = ("SUPER_ADMIN", "CATALOG_ADMIN")) -> ActorContext:
    if not actor.user_id:
        raise RecommendationError(
            code="RECOMMENDATION_UNAUTHORIZED",
            message="Authentication required for admin recommendation endpoints",
            status_code=401,
        )
    if not any(r in allowed_roles for r in actor.roles):
        raise RecommendationError(
            code="RECOMMENDATION_FORBIDDEN",
            message="Insufficient admin role for this recommendation operation",
            status_code=403,
            details={"required_roles": list(allowed_roles)},
        )
    return actor
