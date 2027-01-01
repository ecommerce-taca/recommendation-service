from __future__ import annotations

import base64
import json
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


def _decode_jwt_claims(authorization: str | None) -> tuple[str | None, tuple[str, ...]]:
    """Decode JWT payload claims (sub/user_id and roles) when gateway passes Bearer token directly."""
    if not authorization:
        return None, ()
    parts = authorization.strip().split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None, ()
    token_parts = parts[1].split(".")
    if len(token_parts) < 2:
        return None, ()
    try:
        payload_b64 = token_parts[1]
        payload_b64 += "=" * (-len(payload_b64) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload_b64.encode("ascii")).decode("utf-8"))
        uid = claims.get("sub") or claims.get("user_id") or claims.get("uid") or claims.get("id")
        uid_str = str(uid).strip() if uid is not None and str(uid).strip() else None
        raw_roles = claims.get("roles") or claims.get("role") or []
        if isinstance(raw_roles, str):
            roles = tuple(r.strip().upper() for r in raw_roles.split(",") if r.strip())
        elif isinstance(raw_roles, list):
            roles = tuple(str(r).strip().upper() for r in raw_roles if str(r).strip())
        else:
            roles = ()
        return uid_str, roles
    except Exception:
        return None, ()


def get_actor_context(
    request: Request,
    x_user_id: str | None = Header(default=None, alias="X-User-ID"),
    x_device_id: str | None = Header(default=None, alias="X-Device-ID"),
    x_user_roles: str | None = Header(default=None, alias="X-User-Roles"),
    x_request_id: str | None = Header(default=None, alias="X-Request-ID"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> ActorContext:
    req_id = x_request_id or f"req_{uuid.uuid4().hex[:20]}"
    request.state.request_id = req_id
    roles = tuple(r.strip().upper() for r in (x_user_roles or "").split(",") if r.strip())
    uid = x_user_id.strip() if x_user_id and x_user_id.strip() else None
    if not uid and authorization:
        jwt_uid, jwt_roles = _decode_jwt_claims(authorization)
        if jwt_uid:
            uid = jwt_uid
        if not roles and jwt_roles:
            roles = jwt_roles
    return ActorContext(
        user_id=uid,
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
