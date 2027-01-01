from __future__ import annotations

import asyncio
import json
import os
from collections import defaultdict
from datetime import UTC, datetime

import httpx
import redis.asyncio as aioredis
from elasticsearch import AsyncElasticsearch

from app.ml.embedder import TextEmbedder
from app.storage.es_repo import ElasticsearchRepo
from app.storage.redis_repo import RedisRepo


async def sync_catalog() -> dict:
    es_url = os.getenv("ELASTICSEARCH_URL", "http://127.0.0.1:9200")
    redis_url = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    rec_index = os.getenv("ELASTICSEARCH_INDEX", "taca_rec_items_v1")
    catalog_url = os.getenv("CATALOG_API_URL", "http://127.0.0.1:8888/api/v1/products")

    es = AsyncElasticsearch(hosts=[es_url])
    r = aioredis.from_url(redis_url, decode_responses=True)
    es_repo = ElasticsearchRepo(es, rec_index)
    redis_repo = RedisRepo(r)
    embedder = TextEmbedder()

    # Recreate index cleanly so old imageless/cat-general docs are purged
    if await es.indices.exists(index=rec_index):
        await es.indices.delete(index=rec_index)
    await es_repo.ensure_index()

    # Clear old trending/item feature keys before fresh sync
    for pattern in ("rec:item:feat:*", "rec:trending:*", "rec:cooccur:*", "rec:sku:bit:*"):
        keys = await r.keys(pattern)
        if keys:
            await r.delete(*keys)
    await r.delete("rec:stock:bitmap")

    # Fetch live products from Catalog API (contains real cover_media.url, primary_category_id, shop, price)
    items: list[dict] = []
    async with httpx.AsyncClient(timeout=15) as client:
        for page in range(1, 5):
            resp = await client.get(catalog_url, params={"page": page, "size": 50})
            if resp.status_code != 200:
                break
            payload = resp.json().get("data")
            batch = payload if isinstance(payload, list) else (payload or {}).get("items", [])
            if not batch:
                break
            items.extend(batch)
            if len(batch) < 50:
                break

    by_category: dict[str, list[str]] = defaultdict(list)
    synced = 0
    with_images = 0

    for idx, src in enumerate(items, start=1):
        product_id = str(src.get("product_id") or src.get("id"))
        sku_id = str(src.get("default_sku_id") or src.get("sku_id") or f"sku-{product_id}")
        shop_obj = src.get("shop") if isinstance(src.get("shop"), dict) else {}
        shop_id = str(shop_obj.get("shop_id") or src.get("shop_id") or "shop-default")
        shop_name = str(shop_obj.get("name") or "")
        cat_id = str(src.get("primary_category_id") or src.get("category_id") or "cat-general")
        title = str(src.get("title") or src.get("name") or f"Product {product_id}")

        price_obj = src.get("price") if isinstance(src.get("price"), dict) else {}
        sale_price = float(price_obj.get("sale_price") or price_obj.get("base_price") or src.get("price") or 199000.0)
        base_price = float(price_obj.get("base_price") or sale_price)
        discount_pct = round(max(0.0, (base_price - sale_price) / base_price * 100.0), 1) if base_price > sale_price else 0.0

        rating_obj = src.get("rating_summary") if isinstance(src.get("rating_summary"), dict) else {}
        rating_avg = float(rating_obj.get("avg") or 4.6)
        rating_count = int(rating_obj.get("count") or 0)

        cover = src.get("cover_media") if isinstance(src.get("cover_media"), dict) else {}
        image_url = str(cover.get("url") or src.get("thumbnail_url") or "")
        if image_url:
            with_images += 1

        stock_obj = src.get("stock_display") if isinstance(src.get("stock_display"), dict) else {}
        in_stock = str(stock_obj.get("status", "IN_STOCK")).upper() != "OUT_OF_STOCK"

        # Embed title + shop + category token so same-category & semantic items cluster tightly in 384d HNSW
        text = f"{title} {shop_name} category_{cat_id} category_{cat_id}".strip()
        vec = embedder.embed(text)
        vec_list = vec.tolist() if hasattr(vec, "tolist") else list(vec)

        doc = {
            "sku_id": sku_id,
            "product_id": product_id,
            "shop_id": shop_id,
            "category_id": cat_id,
            "title": title,
            "image_url": image_url,
            "price_vnd": int(sale_price),
            "original_price_vnd": int(base_price),
            "discount_pct": discount_pct,
            "rating_avg": rating_avg,
            "in_stock": in_stock,
            "status": "ACTIVE",
            "embedding": vec_list,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        await es_repo.upsert_item(doc)

        await redis_repo.upsert_item_features(sku_id, {
            "product_id": product_id,
            "shop_id": shop_id,
            "category_id": cat_id,
            "title": title,
            "image_url": image_url,
            "price_vnd": str(int(sale_price)),
            "original_price_vnd": str(int(base_price)),
            "discount_pct": str(discount_pct),
            "rating_avg": str(rating_avg),
            "ctr_7d": str(round(min(0.18, 0.04 + rating_count * 0.002), 4)),
            "cvr_7d": str(round(min(0.12, 0.02 + rating_count * 0.001), 4)),
        })
        await redis_repo.set_sku_stock(sku_id, idx, in_stock=in_stock)
        # Balanced trending score so diverse categories appear on cold-start HOME
        trend_score = float(10.0 + rating_avg * 2.0 + (idx % 7))
        await redis_repo.add_trending("global", sku_id, score=trend_score)
        await redis_repo.add_trending(f"cat:{cat_id}", sku_id, score=trend_score)
        by_category[cat_id].append(sku_id)
        synced += 1

    # Build strong same-category co-occurrence edges
    for cat_id, skus in by_category.items():
        for i, s1 in enumerate(skus):
            for s2 in skus[i + 1 : i + 8]:
                await redis_repo.increment_cooccurrence(s1, s2, 3.0)

    await es.indices.refresh(index=rec_index)
    await es.close()
    await r.aclose()
    return {
        "synced_items": synced,
        "with_images": with_images,
        "categories": {k: len(v) for k, v in by_category.items()},
        "rec_index": rec_index,
    }


if __name__ == "__main__":
    result = asyncio.run(sync_catalog())
    print(json.dumps(result, indent=2))
