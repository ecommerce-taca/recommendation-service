from __future__ import annotations

import hashlib


def assign_variant(experiment_id: str, actor_id: str | None, traffic_split_pct: int) -> str:
    """Consistent hashing bucket = sha256(experiment_id + ':' + actor_id) % 100."""
    pct = max(0, min(100, int(traffic_split_pct)))
    if pct <= 0 or not actor_id:
        return "A"
    if pct >= 100:
        return "B"
    digest = hashlib.sha256(f"{experiment_id}:{actor_id}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    return "B" if bucket < pct else "A"
