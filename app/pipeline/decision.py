from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

REASON_LABELS: dict[str, str] = {
    "SIMILAR_RECENT_VIEW": "Tương tự sản phẩm bạn vừa xem",
    "FREQUENTLY_BOUGHT_TOGETHER": "Thường được mua cùng",
    "BUDGET_MATCH": "Phù hợp ngân sách của bạn",
    "TRENDING_NOW": "Đang thịnh hành",
    "NEW_DISCOVERY": "Khám phá mới dành cho bạn",
}


@dataclass
class DecisionPolicy:
    placement: str = "HOME"
    max_per_shop: int = 2
    max_per_category: int = 4
    bandit_explore_ratio: float = 0.15
    min_stock_threshold: int = 1
    enable_uplift_voucher: bool = True


@dataclass
class RankedCandidate:
    sku_id: str
    product_id: str
    shop_id: str
    category_id: str
    title: str
    price_vnd: int
    rating_avg: float
    pcvr: float
    source_channel: str
    cosine_sim: float = 0.0
    image_url: str = ""
    original_price_vnd: int = 0
    discount_pct: float = 0.0
    co_occur_score: float = 0.0
    is_cold_item: bool = False
    strategic_weight: float = 1.0


@dataclass
class SelectedItem:
    sku_id: str
    product_id: str
    shop_id: str
    category_id: str
    title: str
    image_url: str
    price_vnd: int
    original_price_vnd: int
    discount_pct: float
    rating_avg: float
    rank: int
    score: float
    reason_code: str
    reason_label: str
    source_channel: str
    voucher_hint: dict[str, Any] | None


class DecisionLayer:
    """Stage 4: Expected Value, Diversity Caps, Thompson Sampling Bandit, Uplift Voucher."""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def _reason_for(self, c: RankedCandidate, is_bandit: bool) -> tuple[str, str]:
        if is_bandit:
            code = "NEW_DISCOVERY"
        elif c.source_channel == "CO_OCCURRENCE":
            code = "FREQUENTLY_BOUGHT_TOGETHER"
        elif (c.source_channel == "ES_KNN" and c.cosine_sim >= 0.35) or c.strategic_weight >= 1.5:
            code = "SIMILAR_RECENT_VIEW"
        elif c.discount_pct >= 15.0:
            code = "BUDGET_MATCH"
        else:
            code = "TRENDING_NOW"
        return code, REASON_LABELS[code]

    def _uplift_hint(self, c: RankedCandidate, policy: DecisionPolicy) -> dict[str, Any] | None:
        if not policy.enable_uplift_voucher:
            return None
        # T-Learner uplift heuristic: mid-intent persuadables (0.12 <= pCVR <= 0.45) with price >= 100k
        if 0.12 <= c.pcvr <= 0.45 and c.price_vnd >= 100_000:
            tau = round(min(0.25, 0.08 + (0.45 - c.pcvr) * 0.35), 4)
            if tau >= 0.08:
                return {"eligible": True, "uplift_score": tau}
        return None

    def select(
        self,
        candidates: list[RankedCandidate],
        *,
        policy: DecisionPolicy,
        limit: int = 20,
        bandit_arms: dict[str, tuple[float, float]] | None = None,
    ) -> list[SelectedItem]:
        if not candidates or limit <= 0:
            return []

        arms = bandit_arms or {}
        explore_slots = min(limit, max(0, int(round(limit * float(policy.bandit_explore_ratio)))))
        exploit_slots = max(0, limit - explore_slots)

        # Sort by Revenue-Aware Expected Value with log-dampened price so personalization dominates price skew
        scored = sorted(
            candidates,
            key=lambda c: c.pcvr * (1.0 + 0.06 * float(np.log1p(max(c.price_vnd, 10_000) / 100_000.0))) * c.strategic_weight,
            reverse=True,
        )

        # Track distinct shops per category so single-shop categories aren't artificially capped at 2 items
        shops_per_cat: dict[str, set[str]] = {}
        for c in candidates:
            shops_per_cat.setdefault(c.category_id, set()).add(c.shop_id)

        chosen: list[tuple[RankedCandidate, bool]] = []
        chosen_skus: set[str] = set()
        shop_counts: dict[str, int] = {}
        cat_counts: dict[str, int] = {}

        def try_add(cand: RankedCandidate, is_bandit: bool, enforce_caps: bool = True) -> bool:
            if cand.sku_id in chosen_skus:
                return False
            if enforce_caps:
                is_single_shop_cat = len(shops_per_cat.get(cand.category_id, set())) <= 1
                eff_shop_cap = max(policy.max_per_shop, policy.max_per_category) if is_single_shop_cat else policy.max_per_shop
                if shop_counts.get(cand.shop_id, 0) >= eff_shop_cap:
                    return False
                if cat_counts.get(cand.category_id, 0) >= policy.max_per_category:
                    return False
            chosen.append((cand, is_bandit))
            chosen_skus.add(cand.sku_id)
            shop_counts[cand.shop_id] = shop_counts.get(cand.shop_id, 0) + 1
            cat_counts[cand.category_id] = cat_counts.get(cand.category_id, 0) + 1
            return True

        # 1. Exploit slots with diversity caps
        for cand in scored:
            if len(chosen) >= exploit_slots:
                break
            try_add(cand, is_bandit=False, enforce_caps=True)

        # 2. Bandit explore slots (Thompson Sampling Beta(alpha, beta))
        if explore_slots > 0 and len(chosen) < limit:
            pool = [c for c in candidates if c.sku_id not in chosen_skus]
            bandit_scored: list[tuple[float, RankedCandidate]] = []
            for c in pool:
                a, b = arms.get(c.sku_id, (1.0, 1.0))
                theta = float(self._rng.beta(max(a, 1.0), max(b, 1.0)))
                if c.is_cold_item:
                    theta += 0.05
                bandit_scored.append((theta, c))
            bandit_scored.sort(key=lambda x: x[0], reverse=True)
            for _, cand in bandit_scored:
                if len(chosen) >= limit:
                    break
                try_add(cand, is_bandit=True, enforce_caps=True)

        # 3. Backfill without strict caps only if catalog is small and slots remain
        if len(chosen) < limit:
            for cand in scored:
                if len(chosen) >= limit:
                    break
                try_add(cand, is_bandit=False, enforce_caps=False)

        out: list[SelectedItem] = []
        for idx, (c, is_bandit) in enumerate(chosen[:limit], start=1):
            reason_code, reason_label = self._reason_for(c, is_bandit)
            out.append(
                SelectedItem(
                    sku_id=c.sku_id,
                    product_id=c.product_id,
                    shop_id=c.shop_id,
                    category_id=c.category_id,
                    title=c.title,
                    image_url=c.image_url,
                    price_vnd=c.price_vnd,
                    original_price_vnd=c.original_price_vnd or c.price_vnd,
                    discount_pct=c.discount_pct,
                    rating_avg=c.rating_avg,
                    rank=idx,
                    score=round(float(c.pcvr), 4),
                    reason_code=reason_code,
                    reason_label=reason_label,
                    source_channel="BANDIT" if is_bandit else c.source_channel,
                    voucher_hint=self._uplift_hint(c, policy),
                )
            )
        return out
