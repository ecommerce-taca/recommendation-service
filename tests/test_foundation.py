from pathlib import Path
import json
import pytest
from httpx import ASGITransport, AsyncClient


def test_migrations_define_all_six_control_plane_tables():
    v1 = Path("migrations/V001__init_control_plane.sql").read_text(encoding="utf-8")
    for table in [
        "model_registry",
        "experiments",
        "experiment_metrics_daily",
        "decision_policies",
        "sku_bit_mapping",
        "outbox_events",
    ]:
        assert f"CREATE TABLE IF NOT EXISTS {table}" in v1 or f"CREATE TABLE {table}" in v1

    v2 = Path("migrations/V002__seed_decision_policies.sql").read_text(encoding="utf-8")
    for placement in ("'HOME'", "'PDP'", "'CART'"):
        assert placement in v2


def test_es_index_mapping_matches_spec():
    from scripts.init_es_index import ES_INDEX_MAPPING, DEFAULT_INDEX_NAME

    assert DEFAULT_INDEX_NAME == "taca_rec_items_v1"
    props = ES_INDEX_MAPPING["mappings"]["properties"]
    assert props["sku_id"]["type"] == "keyword"
    assert props["embedding"]["type"] == "dense_vector"
    assert props["embedding"]["dims"] == 384
    assert props["embedding"]["similarity"] == "cosine"
    assert props["embedding"]["index_options"]["type"] == "hnsw"
    assert props["embedding"]["index_options"]["m"] == 16
    assert props["embedding"]["index_options"]["ef_construction"] == 100


@pytest.mark.asyncio
async def test_health_live_and_ready():
    from app.main import create_app

    app = create_app(skip_lifespan_connect=True)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        live = await client.get("/health/live")
        assert live.status_code == 200
        assert live.json()["status"] == "ok"

        ready = await client.get("/health/ready")
        assert ready.status_code in (200, 503)
        body = ready.json()
        assert "checks" in body
        for dep in ("redis", "elasticsearch", "mysql", "onnx_model"):
            assert dep in body["checks"]
