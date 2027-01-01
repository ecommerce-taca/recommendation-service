from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


class FakeRedis:
    def __init__(self) -> None:
        self.profiles: dict[str, dict[str, str]] = {}
        self.sessions: dict[str, list[dict]] = {}

    async def ping(self) -> bool:
        return True

    async def get_user_profile(self, user_id: str) -> dict[str, str]:
        return dict(self.profiles.get(user_id, {}))

    async def upsert_user_profile(self, user_id: str, fields: dict) -> None:
        cur = self.profiles.setdefault(user_id, {})
        for k, v in fields.items():
            cur[k] = str(v)

    async def get_session_events(self, actor_id: str, limit: int = 20) -> list[dict]:
        return list(self.sessions.get(actor_id, []))[:limit]


def _make_client() -> tuple[TestClient, FakeRedis]:
    app = create_app()
    fake = FakeRedis()
    app.state.redis_repo = fake
    return TestClient(app), fake


def test_onboarding_preferences_flow_save_and_skip() -> None:
    client, _ = _make_client()

    # Unauthenticated returns 401
    r_unauth = client.get("/api/v1/telemetry/preferences")
    assert r_unauth.status_code == 401

    headers = {"X-User-ID": "u-new-101"}

    # Brand new user should be prompted
    r0 = client.get("/api/v1/telemetry/preferences", headers=headers)
    assert r0.status_code == 200
    d0 = r0.json()["data"]
    assert d0["should_prompt"] is True
    assert d0["onboarding_completed"] is False
    assert d0["preferred_categories"] == []

    # Save 3 preferred categories
    r1 = client.post(
        "/api/v1/telemetry/preferences",
        headers=headers,
        json={"category_ids": ["cat-sports", "cat-books", "cat-sports", "cat-beauty"], "skipped": False},
    )
    assert r1.status_code == 200
    d1 = r1.json()["data"]
    assert d1["status"] == "SAVED"
    assert d1["preferred_categories"] == ["cat-sports", "cat-books", "cat-beauty"]
    assert d1["onboarding_completed"] is True

    # Subsequent GET should NOT prompt again
    r2 = client.get("/api/v1/telemetry/preferences", headers=headers)
    assert r2.status_code == 200
    d2 = r2.json()["data"]
    assert d2["should_prompt"] is False
    assert d2["preferred_categories"] == ["cat-sports", "cat-books", "cat-beauty"]

    # Skip flow for another user
    h_skip = {"X-User-ID": "u-skip-202"}
    rs = client.post("/api/v1/telemetry/preferences", headers=h_skip, json={"category_ids": [], "skipped": True})
    assert rs.status_code == 200
    assert rs.json()["data"]["status"] == "SKIPPED"
    rs2 = client.get("/api/v1/telemetry/preferences", headers=h_skip)
    assert rs2.json()["data"]["should_prompt"] is False
    assert rs2.json()["data"]["onboarding_skipped"] is True
