import fakeredis.aioredis
import pytest
from httpx import ASGITransport, AsyncClient


@pytest.mark.asyncio
async def test_multi_account_personalization_diverges_by_browsing_history():
    from app.main import create_app
    from app.storage.redis_repo import RedisRepo

    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    redis_repo = RedisRepo(fake_redis)

    for i in range(1, 5):
        sku = f"sku_laptop_{i}"
        await redis_repo.upsert_item_features(sku, {
            "product_id": f"prod_laptop_{i}", "shop_id": f"shop_l_{i}", "category_id": "cat_laptop",
            "title": f"MacBook Pro {i}", "price_vnd": "25000000", "discount_pct": "5", "rating_avg": "4.8", "cvr_7d": "0.03",
        })
        await redis_repo.set_sku_stock(sku, i, in_stock=True)
        await redis_repo.add_trending("global", sku, score=20.0)

    for i in range(1, 5):
        sku = f"sku_home_{i}"
        await redis_repo.upsert_item_features(sku, {
            "product_id": f"prod_home_{i}", "shop_id": f"shop_h_{i}", "category_id": "cat_smarthome",
            "title": f"Smart Plug {i}", "price_vnd": "350000", "discount_pct": "10", "rating_avg": "4.8", "cvr_7d": "0.03",
        })
        await redis_repo.set_sku_stock(sku, 10 + i, in_stock=True)
        await redis_repo.add_trending("global", sku, score=20.0)

    app = create_app(skip_lifespan_connect=True, redis_repo_override=redis_repo)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post(
            "/api/v1/telemetry/events",
            headers={"X-User-Id": "user-laptop-fan"},
            json={"events": [{"event_id": "evt-u-a-1", "event_type": "VIEW_PDP", "sku_id": "sku_laptop_1", "category_id": "cat_laptop"}]},
        )
        await client.post(
            "/api/v1/telemetry/events",
            headers={"X-User-Id": "user-smarthome-fan"},
            json={"events": [{"event_id": "evt-u-b-1", "event_type": "VIEW_PDP", "sku_id": "sku_home_1", "category_id": "cat_smarthome"}]},
        )

        rec_a = (await client.get("/api/v1/recommendations?placement=HOME&limit=4", headers={"X-User-Id": "user-laptop-fan"})).json()["data"]["items"]
        rec_b = (await client.get("/api/v1/recommendations?placement=HOME&limit=4", headers={"X-User-Id": "user-smarthome-fan"})).json()["data"]["items"]

        assert rec_a[0]["category_id"] == "cat_laptop"
        assert rec_b[0]["category_id"] == "cat_smarthome"
        assert [i["sku_id"] for i in rec_a[:3]] != [i["sku_id"] for i in rec_b[:3]]
        assert rec_b[0]["reason_label"] == "Tương tự sản phẩm bạn vừa xem"
