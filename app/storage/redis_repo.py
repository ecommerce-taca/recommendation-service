from __future__ import annotations

import json
import time
from typing import Any

TTL_30D = 30 * 86400
TTL_14D = 14 * 86400
TTL_7D = 7 * 86400
TTL_24H = 86400
TTL_1H = 3600
TTL_5M = 300


class RedisRepo:
    """Online Feature Store & Stock Mask."""

    def __init__(self, client: Any) -> None:
        self.client = client

    async def ping(self) -> bool:
        try:
            return bool(await self.client.ping())
        except Exception:
            return False

    async def check_and_mark_event(self, event_id: str, ttl: int = TTL_24H) -> bool:
        ok = await self.client.set(f"rec:dedup:evt:{event_id}", "1", ex=ttl, nx=True)
        return bool(ok)

    async def check_rate_limit(self, key: str, max_per_min: int = 120) -> bool:
        bucket = f"rec:rl:{key}:{int(time.time() // 60)}"
        count = await self.client.incr(bucket)
        if count == 1:
            await self.client.expire(bucket, 65)
        return int(count) <= max_per_min

    async def set_sku_stock(self, sku_id: str, bit_offset: int, in_stock: bool) -> None:
        pipe = self.client.pipeline()
        pipe.set(f"rec:sku:bit:{sku_id}", str(bit_offset), ex=TTL_30D)
        pipe.setbit("rec:stock:bitmap", int(bit_offset), 1 if in_stock else 0)
        await pipe.execute()

    async def get_sku_bit(self, sku_id: str) -> int | None:
        val = await self.client.get(f"rec:sku:bit:{sku_id}")
        return int(val) if val is not None else None

    async def is_in_stock(self, sku_id: str, default_if_unknown: bool = True) -> bool:
        bit = await self.get_sku_bit(sku_id)
        if bit is None:
            return default_if_unknown
        val = await self.client.getbit("rec:stock:bitmap", bit)
        return bool(val)

    async def filter_in_stock(self, sku_ids: list[str], default_if_unknown: bool = True) -> set[str]:
        if not sku_ids:
            return set()
        pipe = self.client.pipeline()
        for sku in sku_ids:
            pipe.get(f"rec:sku:bit:{sku}")
        bits = await pipe.execute()
        in_stock: set[str] = set()
        to_check: list[tuple[str, int]] = []
        for sku, b in zip(sku_ids, bits):
            if b is None:
                if default_if_unknown:
                    in_stock.add(sku)
            else:
                to_check.append((sku, int(b)))
        if to_check:
            p2 = self.client.pipeline()
            for _, offset in to_check:
                p2.getbit("rec:stock:bitmap", offset)
            vals = await p2.execute()
            for (sku, _), v in zip(to_check, vals):
                if v:
                    in_stock.add(sku)
        return in_stock

    async def push_session_event(self, actor_id: str, entry: dict[str, Any]) -> None:
        key = f"rec:session:{actor_id}"
        pipe = self.client.pipeline()
        pipe.lpush(key, json.dumps(entry, ensure_ascii=False))
        pipe.ltrim(key, 0, 19)
        pipe.expire(key, TTL_7D)
        await pipe.execute()

    async def get_session_events(self, actor_id: str, limit: int = 20) -> list[dict[str, Any]]:
        raw = await self.client.lrange(f"rec:session:{actor_id}", 0, max(limit - 1, 0))
        out: list[dict[str, Any]] = []
        for item in raw:
            try:
                out.append(json.loads(item))
            except Exception:
                continue
        return out

    async def stitch_identity(self, user_id: str, device_id: str) -> int:
        anon_key = f"rec:session:anon:{device_id}"
        user_key = f"rec:session:user:{user_id}"
        anon_items = await self.client.lrange(anon_key, 0, 19)
        if not anon_items:
            return 0
        existing_raw = await self.client.lrange(user_key, 0, 19)
        merged: list[str] = []
        seen: set[str] = set()
        for raw in list(anon_items) + list(existing_raw):
            try:
                sku = json.loads(raw).get("sku_id")
            except Exception:
                sku = raw
            marker = str(sku)
            if marker not in seen:
                seen.add(marker)
                merged.append(raw)
            if len(merged) >= 20:
                break
        pipe = self.client.pipeline()
        pipe.delete(user_key)
        if merged:
            pipe.rpush(user_key, *merged)
            pipe.expire(user_key, TTL_7D)
        pipe.delete(anon_key)
        await pipe.execute()
        return len(anon_items)

    async def upsert_user_profile(self, user_id: str, fields: dict[str, Any]) -> None:
        key = f"rec:user:profile:{user_id}"
        mapping = {k: str(v) for k, v in fields.items()}
        pipe = self.client.pipeline()
        pipe.hset(key, mapping=mapping)
        pipe.expire(key, TTL_30D)
        await pipe.execute()

    async def get_user_profile(self, user_id: str) -> dict[str, str]:
        return await self.client.hgetall(f"rec:user:profile:{user_id}") or {}

    async def add_bought_skus(self, user_id: str, sku_ids: list[str]) -> None:
        if not sku_ids:
            return
        key = f"rec:user:bought:{user_id}"
        pipe = self.client.pipeline()
        pipe.sadd(key, *sku_ids)
        pipe.expire(key, TTL_30D)
        await pipe.execute()

    async def get_bought_skus(self, user_id: str) -> set[str]:
        res = await self.client.smembers(f"rec:user:bought:{user_id}")
        return set(res or [])

    async def upsert_item_features(self, sku_id: str, fields: dict[str, Any]) -> None:
        key = f"rec:item:feat:{sku_id}"
        mapping = {k: str(v) for k, v in fields.items() if v is not None}
        if not mapping:
            return
        pipe = self.client.pipeline()
        pipe.hset(key, mapping=mapping)
        pipe.expire(key, TTL_14D)
        await pipe.execute()

    async def get_items_features(self, sku_ids: list[str]) -> dict[str, dict[str, str]]:
        if not sku_ids:
            return {}
        pipe = self.client.pipeline()
        for sku in sku_ids:
            pipe.hgetall(f"rec:item:feat:{sku}")
        rows = await pipe.execute()
        return {sku: (row or {}) for sku, row in zip(sku_ids, rows)}

    async def increment_cooccurrence(self, sku_a: str, sku_b: str, delta: float = 1.0) -> None:
        if sku_a == sku_b:
            return
        pipe = self.client.pipeline()
        for src, dst in ((sku_a, sku_b), (sku_b, sku_a)):
            key = f"rec:cooccur:{src}"
            pipe.zincrby(key, delta, dst)
            pipe.zremrangebyrank(key, 0, -51)
            pipe.expire(key, TTL_14D)
        await pipe.execute()

    async def get_cooccur_skus(self, sku_id: str, limit: int = 50) -> list[tuple[str, float]]:
        rows = await self.client.zrevrange(f"rec:cooccur:{sku_id}", 0, max(limit - 1, 0), withscores=True)
        return [(str(m), float(s)) for m, s in rows]

    async def add_trending(self, scope: str, sku_id: str, score: float) -> None:
        key = f"rec:trending:{scope}"
        pipe = self.client.pipeline()
        pipe.zincrby(key, score, sku_id)
        pipe.zremrangebyrank(key, 0, -201)
        pipe.expire(key, TTL_1H)
        await pipe.execute()

    async def get_trending(self, scope: str = "global", limit: int = 50) -> list[tuple[str, float]]:
        rows = await self.client.zrevrange(f"rec:trending:{scope}", 0, max(limit - 1, 0), withscores=True)
        return [(str(m), float(s)) for m, s in rows]

    async def update_bandit_arm(self, sku_id: str, reward: bool) -> None:
        key = f"rec:bandit:arm:{sku_id}"
        field = "alpha" if reward else "beta"
        pipe = self.client.pipeline()
        pipe.hincrbyfloat(key, field, 1.0)
        pipe.expire(key, TTL_30D)
        await pipe.execute()

    async def get_bandit_arm(self, sku_id: str) -> tuple[float, float]:
        row = await self.client.hgetall(f"rec:bandit:arm:{sku_id}") or {}
        alpha = float(row.get("alpha", 0.0)) + 1.0
        beta = float(row.get("beta", 0.0)) + 1.0
        return alpha, beta

    async def get_bandit_arms_batch(self, sku_ids: list[str]) -> dict[str, tuple[float, float]]:
        if not sku_ids:
            return {}
        pipe = self.client.pipeline()
        for sku in sku_ids:
            pipe.hgetall(f"rec:bandit:arm:{sku}")
        rows = await pipe.execute()
        out: dict[str, tuple[float, float]] = {}
        for sku, row in zip(sku_ids, rows):
            r = row or {}
            out[sku] = (float(r.get("alpha", 0.0)) + 1.0, float(r.get("beta", 0.0)) + 1.0)
        return out

    async def get_cached_policy(self, placement: str) -> dict[str, Any] | None:
        raw = await self.client.get(f"rec:policy:{placement}")
        return json.loads(raw) if raw else None

    async def set_cached_policy(self, placement: str, policy: dict[str, Any]) -> None:
        await self.client.set(f"rec:policy:{placement}", json.dumps(policy), ex=TTL_5M)

    async def invalidate_policy(self, placement: str) -> None:
        await self.client.delete(f"rec:policy:{placement}")
