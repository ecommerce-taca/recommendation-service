from __future__ import annotations

from collections.abc import Awaitable, Callable
from itertools import combinations
from typing import Any

from app.ml.embedder import TextEmbedder
from app.storage.redis_repo import RedisRepo


class CatalogEventProcessor:
    def __init__(
        self,
        redis_repo: RedisRepo,
        es_repo: Any | None,
        embedder: TextEmbedder,
        dlq_sink: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self.redis_repo = redis_repo
        self.es_repo = es_repo
        self.embedder = embedder
        self.dlq_sink = dlq_sink

    async def process(self, event: dict[str, Any]) -> str:
        event_id = str(event.get("event_id") or "")
        payload = event.get("payload") or {}
        sku_id = payload.get("sku_id") or payload.get("product_id")
        if not event_id or not sku_id:
            if self.dlq_sink:
                self.dlq_sink({"topic": "recommendation.events.dlq.v1", "reason": "missing_fields", "event": event})
            return "dlq"

        if not await self.redis_repo.check_and_mark_event(event_id):
            return "deduplicated"

        title = str(payload.get("title") or payload.get("name") or sku_id)
        category_id = str(payload.get("category_id") or "cat_general")
        category_name = str(payload.get("category_name") or category_id)
        brand = str(payload.get("brand") or "")
        short_attrs = str(payload.get("short_attributes") or "")
        price_vnd = int(payload.get("price_vnd") or payload.get("price") or 0)
        original_price_vnd = int(payload.get("original_price_vnd") or price_vnd)
        discount_pct = float(payload.get("discount_pct") or (
            max(0.0, (original_price_vnd - price_vnd) * 100.0 / original_price_vnd) if original_price_vnd > 0 else 0.0
        ))
        rating_avg = float(payload.get("rating_avg") or 4.5)
        shop_id = str(payload.get("shop_id") or "shop_default")
        product_id = str(payload.get("product_id") or sku_id)
        status = str(payload.get("status") or "ACTIVE").upper()
        in_stock = bool(payload.get("in_stock", True))
        image_url = str(payload.get("image_url") or "")

        embedding = self.embedder.embed_product(title, category_name, brand, short_attrs)
        doc = {
            "sku_id": str(sku_id),
            "product_id": product_id,
            "shop_id": shop_id,
            "category_id": category_id,
            "title": title,
            "image_url": image_url,
            "price_vnd": price_vnd,
            "original_price_vnd": original_price_vnd,
            "discount_pct": round(discount_pct, 2),
            "rating_avg": rating_avg,
            "status": status,
            "in_stock": in_stock,
            "embedding": embedding,
        }
        if self.es_repo is not None:
            await self.es_repo.upsert_item(doc)

        await self.redis_repo.upsert_item_features(
            str(sku_id),
            {
                "product_id": product_id,
                "shop_id": shop_id,
                "category_id": category_id,
                "title": title,
                "image_url": image_url,
                "price_vnd": price_vnd,
                "original_price_vnd": original_price_vnd,
                "discount_pct": round(discount_pct, 2),
                "rating_avg": rating_avg,
                "ctr_7d": float(payload.get("ctr_7d", 0.05)),
                "cvr_7d": float(payload.get("cvr_7d", 0.02)),
            },
        )
        if status == "ACTIVE":
            base_score = max(1.0, rating_avg * 2.0)
            await self.redis_repo.add_trending("global", str(sku_id), base_score)
            await self.redis_repo.add_trending(f"cat:{category_id}", str(sku_id), base_score)
        return "processed"


class InventoryEventProcessor:
    def __init__(
        self,
        redis_repo: RedisRepo,
        allocate_bit_fn: Callable[[str], Awaitable[int]],
        min_stock_threshold: int = 1,
        dlq_sink: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self.redis_repo = redis_repo
        self.allocate_bit_fn = allocate_bit_fn
        self.min_stock_threshold = min_stock_threshold
        self.dlq_sink = dlq_sink

    async def process(self, event: dict[str, Any]) -> str:
        event_id = str(event.get("event_id") or "")
        payload = event.get("payload") or {}
        sku_id = payload.get("sku_id")
        qty = payload.get("available_qty")
        if qty is None:
            qty = payload.get("available")
        if not event_id or not sku_id or qty is None:
            if self.dlq_sink:
                self.dlq_sink({"topic": "recommendation.events.dlq.v1", "reason": "invalid_inventory_event", "event": event})
            return "dlq"

        if not await self.redis_repo.check_and_mark_event(event_id):
            return "deduplicated"

        bit_offset = await self.redis_repo.get_sku_bit(str(sku_id))
        if bit_offset is None:
            bit_offset = await self.allocate_bit_fn(str(sku_id))
        in_stock = int(qty) >= self.min_stock_threshold
        await self.redis_repo.set_sku_stock(str(sku_id), bit_offset, in_stock)
        return "processed"


class OrderEventProcessor:
    def __init__(
        self,
        redis_repo: RedisRepo,
        dlq_sink: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self.redis_repo = redis_repo
        self.dlq_sink = dlq_sink

    async def process(self, event: dict[str, Any]) -> str:
        event_id = str(event.get("event_id") or "")
        payload = event.get("payload") or {}
        items = payload.get("items") or []
        if not event_id or not isinstance(items, list) or not items:
            if self.dlq_sink:
                self.dlq_sink({"topic": "recommendation.events.dlq.v1", "reason": "invalid_order_event", "event": event})
            return "dlq"

        if not await self.redis_repo.check_and_mark_event(event_id):
            return "deduplicated"

        sku_ids = [str(it["sku_id"]) for it in items if it.get("sku_id")]
        user_id = payload.get("user_id")
        if user_id and sku_ids:
            await self.redis_repo.add_bought_skus(str(user_id), sku_ids)
            prices = [float(it.get("price_vnd") or it.get("price") or 0) for it in items]
            order_total = sum(prices)
            prof = await self.redis_repo.get_user_profile(str(user_id))
            prev_orders = int(float(prof.get("total_orders_90d", "0")))
            prev_aov = float(prof.get("avg_order_value", "0"))
            new_orders = prev_orders + 1
            new_aov = ((prev_aov * prev_orders) + order_total) / new_orders if order_total > 0 else prev_aov
            await self.redis_repo.upsert_user_profile(
                str(user_id),
                {
                    "total_orders_90d": new_orders,
                    "avg_order_value": round(new_aov, 2),
                    "price_sensitivity": prof.get("price_sensitivity", "0.5"),
                },
            )

        for a, b in combinations(sku_ids, 2):
            await self.redis_repo.increment_cooccurrence(a, b, delta=2.0)

        for sku in sku_ids:
            await self.redis_repo.update_bandit_arm(sku, reward=True)
            await self.redis_repo.add_trending("global", sku, score=5.0)
        return "processed"
