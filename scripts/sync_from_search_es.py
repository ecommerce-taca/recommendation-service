from __future__ import annotations

import asyncio
import json
import os
from collections import defaultdict
from datetime import UTC, datetime

import redis.asyncio as aioredis
from elasticsearch import AsyncElasticsearch

from app.ml.embedder import TextEmbedder
from app.storage.es_repo import ElasticsearchRepo
from app.storage.redis_repo import RedisRepo


async def sync_catalog() -> dict:
    es_url = os.getenv("ELASTICSEARCH_URL", "http://127.0.0.1:9200")
    redis_url = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    rec_index = os.getenv("ELASTICSEARCH_INDEX", "taca_rec_items_v1")

    es = AsyncElasticsearch(hosts=[es_url])
    r = aioredis.from_url(redis_url, decode_responses=True)
    es_repo = ElasticsearchRepo(es, rec_index)
    redis_repo = RedisRepo(r)
    embedder = TextEmbedder()

    await es_repo.ensure_index()

    # Read all products from live search index products-v1-*
    resp = await es.search(
        index="products-v1-*",
        body={"size": 500, "query": {"match_all": {}}},
    )
    hits = resp.get("hits", {}).get("hits", [])
    by_category: dict[str, list[str]] = defaultdict(list)
    synced = 0

    for idx, hit in enumerate(hits, start=1):
        src = hit.get("_source", {})
        product_id = str(src.get("id") or src.get("productId") or hit.get("_id"))
        sku_id = str(src.get("skuId") or src.get("defaultSkuId") or f"sku-{product_id}")
        shop_id = str(src.get("shopId") or src.get("shop_id") or "shop-default")
        cat_id = str(src.get("categoryId") or src.get("category_id") or "cat-general")
        cat_name = str(src.get("categoryName") or src.get("category_name") or "")
        title = str(src.get("name") or src.get("title") or f"Product {product_id}")
        brand = str(src.get("brandName") or src.get("brand") or "")
        price_vnd = float(src.get("minPrice") or src.get("price") or src.get("basePrice") or 199000.0)
        orig_price = float(src.get("originalPrice") or src.get("maxPrice") or price_vnd)
        discount_pct = round(max(0.0, (orig_price - price_vnd) / orig_price * 100.0), 1) if orig_price > price_vnd else 0.0
        rating_avg = float(src.get("ratingAverage") or src.get("rating") or 4.7)
        sold_count = int(src.get("soldCount") or src.get("totalSold") or 10)
        image_url = ""
        imgs = src.get("images") or src.get("imageUrls") or []
        if isinstance(imgs, list) and imgs:
            first = imgs[0]
            image_url = first.get("url", "") if isinstance(first, dict) else str(first)
        elif src.get("thumbnailUrl") or src.get("imageUrl"):
            image_url = str(src.get("thumbnailUrl") or src.get("imageUrl"))

        text = f"{title} {brand} {cat_name} {src.get('description') or ''}".strip()
        vec = embedder.embed(text)

        doc = {
            "sku_id": sku_id,
            "product_id": product_id,
            "shop_id": shop_id,
            "category_id": cat_id,
            "title": title,
            "price_vnd": price_vnd,
            "rating_avg": rating_avg,
            "in_stock": True,
            "status": "ACTIVE",
            "embedding_vector": vec.tolist() if hasattr(vec, "tolist") else list(vec),
            "updated_at": datetime.now(UTC).isoformat(),
        }
        await es_repo.upsert_item(doc)

        await redis_repo.upsert_item_features(sku_id, {
            "product_id": product_id,
            "shop_id": shop_id,
            "category_id": cat_id,
            "title": title,
            "image_url": image_url,
            "price_vnd": str(price_vnd),
            "discount_pct": str(discount_pct),
            "rating_avg": str(rating_avg),
            "ctr_7d": str(round(min(0.18, 0.03 + sold_count * 0.001), 4)),
            "cvr_7d": str(round(min(0.12, 0.015 + sold_count * 0.0005), 4)),
        })
        await redis_repo.set_sku_stock(sku_id, idx, in_stock=True)
        trend_score = float(max(1.0, sold_count + rating_avg * 5.0))
        await redis_repo.add_trending("global", sku_id, score=trend_score)
        await redis_repo.add_trending(f"cat:{cat_id}", sku_id, score=trend_score)
        by_category[cat_id].append(sku_id)
        synced += 1

    # Seed initial co-occurrence edges within same category so PDP/CART have rich candidates immediately
    for cat_id, skus in by_category.items():
        for i, s1 in enumerate(skus):
            for s2 in skus[i + 1 : i + 6]:
                await redis_repo.increment_cooccurrence(s1, s2, weight=2.0)

    await es.indices.refresh(index=rec_index)
    await es.close()
    await r.aclose()
    return {"synced_items": synced, "categories": len(by_category), "rec_index": rec_index}


if __name__ == "__main__":
    result = asyncio.run(sync_catalog())
    print(json.dumps(result, indent=2))
