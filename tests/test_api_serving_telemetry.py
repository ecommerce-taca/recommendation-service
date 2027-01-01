import fakeredis.aioredis
import pytest
from httpx import ASGITransport, AsyncClient


@pytest.mark.asyncio
async def test_telemetry_events_dedup_stitch_and_recommendations_flow():
    from app.main import create_app
    from app.storage.redis_repo import RedisRepo

    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    redis_repo = RedisRepo(fake_redis)

    # Seed 5 items in Redis trending + stock bitmap
    for i in range(1, 6):
        sku = f"sku_{i}"
        await redis_repo.upsert_item_features(sku, {
            "product_id": f"prod_{i}",
            "shop_id": f"shop_{i}",
            "category_id": "cat_shoes" if i <= 3 else "cat_tech",
            "title": f"Product {i}",
            "price_vnd": str(200000 * i),
            "discount_pct": "10",
            "rating_avg": "4.8",
            "ctr_7d": "0.06",
            "cvr_7d": "0.03",
        })
        await redis_repo.set_sku_stock(sku, i, in_stock=(i != 2))  # sku_2 OUT OF STOCK
        await redis_repo.add_trending("global", sku, score=10.0 + i)

    app = create_app(skip_lifespan_connect=True, redis_repo_override=redis_repo)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Invalid placement -> 400 RECOMMENDATION_INVALID_PLACEMENT
        bad = await client.get("/api/v1/recommendations?placement=INVALID")
        assert bad.status_code == 400
        assert bad.json()["error"]["code"] == "RECOMMENDATION_INVALID_PLACEMENT"

        # 2. Missing seed_sku on PDP -> 400 RECOMMENDATION_MISSING_SEED_SKU
        bad_pdp = await client.get("/api/v1/recommendations?placement=PDP")
        assert bad_pdp.status_code == 400
        assert bad_pdp.json()["error"]["code"] == "RECOMMENDATION_MISSING_SEED_SKU"

        # 3. Cold-start HOME -> excludes out-of-stock sku_2
        home = await client.get("/api/v1/recommendations?placement=HOME&limit=10", headers={"X-Device-ID": "dev-1"})
        assert home.status_code == 200
        body = home.json()
        skus = [it["sku_id"] for it in body["data"]["items"]]
        assert "sku_2" not in skus
        assert len(skus) == 4
        assert "request_id" in body["meta"]

        # 4. Telemetry batch + dedup
        evt = {
            "events": [{
                "event_id": "550e8400-e29b-41d4-a716-446655440001",
                "event_type": "VIEW_PDP",
                "sku_id": "sku_1",
                "product_id": "prod_1",
                "category_id": "cat_shoes",
                "shop_id": "shop_1",
                "placement": "HOME",
            }]
        }
        t1 = await client.post("/api/v1/telemetry/events", json=evt, headers={"X-Device-ID": "dev-1"})
        assert t1.status_code == 202
        assert t1.json()["data"]["accepted"] == 1
        t2 = await client.post("/api/v1/telemetry/events", json=evt, headers={"X-Device-ID": "dev-1"})
        assert t2.status_code == 202
        assert t2.json()["data"]["deduplicated"] == 1

        # 5. Identity stitch
        st = await client.post(
            "/api/v1/telemetry/identity/stitch",
            json={},
            headers={"X-User-ID": "usr_42", "X-Device-ID": "dev-1"},
        )
        assert st.status_code == 200
        assert st.json()["data"]["status"] == "STITCHED"
        assert st.json()["data"]["merged_session_items"] == 1
