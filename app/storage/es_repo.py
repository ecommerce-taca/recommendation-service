from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from scripts.init_es_index import DEFAULT_INDEX_NAME, ES_INDEX_MAPPING


class ElasticsearchRepo:
    def __init__(self, client: Any, index_name: str = DEFAULT_INDEX_NAME) -> None:
        self.client = client
        self.index_name = index_name

    async def ping(self) -> bool:
        try:
            return bool(await self.client.ping())
        except Exception:
            return False

    async def ensure_index(self) -> None:
        exists = await self.client.indices.exists(index=self.index_name)
        if not exists:
            await self.client.indices.create(index=self.index_name, body=ES_INDEX_MAPPING)

    async def upsert_item(self, doc: dict[str, Any]) -> None:
        doc = dict(doc)
        doc.setdefault("updated_at", datetime.now(timezone.utc).isoformat())
        await self.client.index(index=self.index_name, id=str(doc["sku_id"]), document=doc)

    async def get_items_by_skus(self, sku_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not sku_ids:
            return {}
        try:
            resp = await self.client.mget(index=self.index_name, ids=sku_ids)
            out: dict[str, dict[str, Any]] = {}
            for d in resp.get("docs", []):
                if d.get("found") and d.get("_source"):
                    out[str(d["_id"])] = d["_source"]
            return out
        except Exception:
            return {}

    async def knn_search(
        self,
        query_vector: list[float],
        k: int = 150,
        num_candidates: int = 300,
        category_id: str | None = None,
    ) -> list[dict[str, Any]]:
        filters: list[dict[str, Any]] = [{"term": {"status": "ACTIVE"}}]
        if category_id:
            filters.append({"term": {"category_id": category_id}})
        body: dict[str, Any] = {
            "size": k,
            "_source": {"excludes": ["embedding"]},
            "knn": {
                "field": "embedding",
                "query_vector": query_vector,
                "k": k,
                "num_candidates": max(num_candidates, k),
                "filter": {"bool": {"filter": filters}},
            },
        }
        resp = await self.client.search(index=self.index_name, body=body)
        hits = resp.get("hits", {}).get("hits", [])
        results: list[dict[str, Any]] = []
        for h in hits:
            src = dict(h.get("_source") or {})
            src["_score"] = float(h.get("_score") or 0.0)
            results.append(src)
        return results

    async def list_active_items(self, limit: int = 100, category_id: str | None = None) -> list[dict[str, Any]]:
        filters: list[dict[str, Any]] = [{"term": {"status": "ACTIVE"}}]
        if category_id:
            filters.append({"term": {"category_id": category_id}})
        body: dict[str, Any] = {
            "size": limit,
            "_source": {"excludes": ["embedding"]},
            "query": {"bool": {"filter": filters}},
            "sort": [{"rating_avg": {"order": "desc", "missing": "_last"}}],
        }
        resp = await self.client.search(index=self.index_name, body=body)
        return [dict(h.get("_source") or {}) for h in resp.get("hits", {}).get("hits", [])]
