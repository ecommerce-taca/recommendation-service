import math

import fakeredis.aioredis
import pytest


@pytest.mark.asyncio
async def test_embedder_returns_l2_normalized_384d_vector():
    from app.ml.embedder import TextEmbedder

    emb = TextEmbedder(backend="hash")
    v1 = emb.embed("Giày chạy bộ Nike Air Zoom | Giày thể thao | Nike")
    v2 = emb.embed("Giày chạy bộ Nike Pegasus | Giày thể thao | Nike")
    v3 = emb.embed("Nồi cơm điện tử Panasonic 1.8L | Gia dụng | Panasonic")

    assert len(v1) == 384
    norm = math.sqrt(sum(x * x for x in v1))
    assert abs(norm - 1.0) < 1e-4

    cos_similar = sum(a * b for a, b in zip(v1, v2))
    cos_diff = sum(a * b for a, b in zip(v1, v3))
    assert cos_similar > cos_diff


@pytest.mark.asyncio
async def test_inventory_consumer_updates_stock_bitmap_and_deduplicates():
    from app.storage.redis_repo import RedisRepo
    from app.workers.consumers import InventoryEventProcessor

    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    repo = RedisRepo(fake_redis)
    dlq = []
    bit_map: dict[str, int] = {}

    async def alloc_bit(sku_id: str) -> int:
        if sku_id not in bit_map:
            bit_map[sku_id] = len(bit_map) + 1
        return bit_map[sku_id]

    proc = InventoryEventProcessor(repo, allocate_bit_fn=alloc_bit, dlq_sink=dlq.append)

    res1 = await proc.process({
        "event_id": "evt-inv-1",
        "event_type": "inventory.stock_snapshot.updated",
        "payload": {"sku_id": "sku_100", "available_qty": 15},
    })
    assert res1 == "processed"
    assert await repo.is_in_stock("sku_100") is True

    # Duplicate event_id must be ignored
    res_dup = await proc.process({
        "event_id": "evt-inv-1",
        "event_type": "inventory.stock_snapshot.updated",
        "payload": {"sku_id": "sku_100", "available_qty": 0},
    })
    assert res_dup == "deduplicated"
    assert await repo.is_in_stock("sku_100") is True

    # Stock drops to 0 -> bitmap flipped to 0
    res2 = await proc.process({
        "event_id": "evt-inv-2",
        "event_type": "inventory.stock_snapshot.updated",
        "payload": {"sku_id": "sku_100", "available_qty": 0},
    })
    assert res2 == "processed"
    assert await repo.is_in_stock("sku_100") is False

    # Malformed event -> routed to DLQ
    res_bad = await proc.process({"event_id": "evt-bad", "payload": {}})
    assert res_bad == "dlq"
    assert len(dlq) == 1


@pytest.mark.asyncio
async def test_order_consumer_updates_cooccurrence_bought_and_bandit():
    from app.storage.redis_repo import RedisRepo
    from app.workers.consumers import OrderEventProcessor

    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    repo = RedisRepo(fake_redis)
    proc = OrderEventProcessor(repo)

    res = await proc.process({
        "event_id": "evt-ord-1",
        "event_type": "order.completed",
        "payload": {
            "user_id": "usr_1",
            "items": [
                {"sku_id": "sku_a", "price_vnd": 300000, "category_id": "cat_1"},
                {"sku_id": "sku_b", "price_vnd": 150000, "category_id": "cat_2"},
            ],
        },
    })
    assert res == "processed"
    bought = await repo.get_bought_skus("usr_1")
    assert {"sku_a", "sku_b"}.issubset(bought)

    co = await repo.get_cooccur_skus("sku_a", limit=5)
    assert any(sku == "sku_b" for sku, _ in co)

    alpha, beta = await repo.get_bandit_arm("sku_a")
    assert alpha >= 2.0
    assert beta >= 1.0
