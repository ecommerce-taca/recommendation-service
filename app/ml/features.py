from __future__ import annotations

import json
from typing import Any

import numpy as np

FEATURE_NAMES: list[str] = [
    "user_avg_order_value",
    "user_price_sensitivity",
    "user_total_orders_90d",
    "user_top_cat_affinity",
    "item_price_vnd",
    "item_discount_pct",
    "item_rating_avg",
    "item_cvr_7d",
    "cosine_sim_session",
    "price_ratio_to_user_avg",
    "same_category_as_last_click",
    "co_occur_score",
    "shop_affinity_score",
    "placement_id",
    "hour_of_day_bucket",
    "is_weekend",
]

PLACEMENT_TO_ID: dict[str, int] = {"HOME": 0, "PDP": 1, "CART": 2}


def _f(val: Any, default: float = 0.0) -> float:
    try:
        return float(val) if val is not None and val != "" else default
    except (ValueError, TypeError):
        return default


def build_feature_vector(
    user_profile: dict[str, Any],
    item_feat: dict[str, Any],
    *,
    cosine_sim_session: float = 0.0,
    last_click_category: str | None = None,
    co_occur_score: float = 0.0,
    shop_affinity_score: float = 0.0,
    placement: str = "HOME",
    hour_utc: int = 12,
    is_weekend: int = 0,
) -> np.ndarray:
    u_aov = _f(user_profile.get("avg_order_value"), 350000.0)
    u_sens = _f(user_profile.get("price_sensitivity"), 0.5)
    u_orders = _f(user_profile.get("total_orders_90d"), 0.0)

    item_cat = str(item_feat.get("category_id") or "")
    u_top_cat_aff = 0.0
    raw_cats = user_profile.get("top_categories_json")
    if raw_cats and item_cat:
        try:
            cat_map = json.loads(raw_cats) if isinstance(raw_cats, str) else raw_cats
            if isinstance(cat_map, dict):
                u_top_cat_aff = _f(cat_map.get(item_cat), 0.0)
        except Exception:
            u_top_cat_aff = 0.0

    i_price = _f(item_feat.get("price_vnd"), 0.0)
    i_disc = _f(item_feat.get("discount_pct"), 0.0)
    i_rating = _f(item_feat.get("rating_avg"), 4.5)
    i_cvr = _f(item_feat.get("cvr_7d"), 0.02)

    price_ratio = i_price / max(u_aov, 1.0)
    same_cat = 1.0 if (last_click_category and item_cat and last_click_category == item_cat) else 0.0
    p_id = float(PLACEMENT_TO_ID.get(placement.upper(), 0))
    hour_bucket = float(max(0, min(5, int(hour_utc) // 4)))
    wknd = 1.0 if is_weekend else 0.0

    return np.array(
        [
            u_aov,
            u_sens,
            u_orders,
            u_top_cat_aff,
            i_price,
            i_disc,
            i_rating,
            i_cvr,
            float(cosine_sim_session),
            float(price_ratio),
            same_cat,
            float(co_occur_score),
            float(shop_affinity_score),
            p_id,
            hour_bucket,
            wknd,
        ],
        dtype=np.float32,
    )
