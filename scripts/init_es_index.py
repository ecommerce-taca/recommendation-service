"""Initialize Elasticsearch vector index taca_rec_items_v1."""
from __future__ import annotations

import asyncio
import os

from elasticsearch import AsyncElasticsearch

DEFAULT_INDEX_NAME = "taca_rec_items_v1"

ES_INDEX_MAPPING: dict = {
    "mappings": {
        "properties": {
            "sku_id": {"type": "keyword"},
            "product_id": {"type": "keyword"},
            "shop_id": {"type": "keyword"},
            "category_id": {"type": "keyword"},
            "title": {"type": "text"},
            "image_url": {"type": "keyword", "index": False},
            "price_vnd": {"type": "long"},
            "original_price_vnd": {"type": "long"},
            "discount_pct": {"type": "float"},
            "rating_avg": {"type": "float"},
            "status": {"type": "keyword"},
            "in_stock": {"type": "boolean"},
            "embedding": {
                "type": "dense_vector",
                "dims": 384,
                "index": True,
                "similarity": "cosine",
                "index_options": {
                    "type": "hnsw",
                    "m": 16,
                    "ef_construction": 100,
                },
            },
            "updated_at": {"type": "date"},
        }
    }
}


async def ensure_index(
    es_url: str | None = None,
    index_name: str = DEFAULT_INDEX_NAME,
) -> bool:
    url = es_url or os.getenv("ELASTICSEARCH_URL", "http://127.0.0.1:9200")
    client = AsyncElasticsearch(hosts=[url])
    try:
        exists = await client.indices.exists(index=index_name)
        if not exists:
            await client.indices.create(index=index_name, body=ES_INDEX_MAPPING)
            return True
        return False
    finally:
        await client.close()


if __name__ == "__main__":
    created = asyncio.run(ensure_index())
    print(f"Index {DEFAULT_INDEX_NAME}: {'created' if created else 'already exists'}")
