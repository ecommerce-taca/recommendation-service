import numpy as np


def test_16_shared_features_order_and_values():
    from app.ml.features import FEATURE_NAMES, build_feature_vector

    assert len(FEATURE_NAMES) == 16
    assert FEATURE_NAMES == [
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
    vec = build_feature_vector(
        user_profile={"avg_order_value": "420000", "price_sensitivity": "0.6", "total_orders_90d": "5"},
        item_feat={"price_vnd": "450000", "discount_pct": "15", "rating_avg": "4.8", "cvr_7d": "0.04", "category_id": "cat_shoes"},
        cosine_sim_session=0.89,
        last_click_category="cat_shoes",
        co_occur_score=3.0,
        shop_affinity_score=0.5,
        placement="HOME",
        hour_utc=10,
        is_weekend=1,
    )
    assert vec.shape == (16,)
    assert vec.dtype == np.float32
    assert abs(vec[9] - (450000.0 / 420000.0)) < 1e-4
    assert vec[10] == 1.0  # same_category_as_last_click
    assert vec[13] == 0.0  # HOME


def test_decision_layer_diversity_caps_and_uplift_and_bandit():
    from app.pipeline.decision import DecisionLayer, DecisionPolicy, RankedCandidate

    policy = DecisionPolicy(
        placement="HOME",
        max_per_shop=2,
        max_per_category=3,
        bandit_explore_ratio=0.2,
        min_stock_threshold=1,
        enable_uplift_voucher=True,
    )
    cands = [
        RankedCandidate(sku_id=f"sku_{i}", product_id=f"p_{i}", shop_id="shop_1" if i < 4 else f"shop_{i}",
                        category_id="cat_1" if i < 5 else f"cat_{i}", title=f"Item {i}",
                        price_vnd=300000, rating_avg=4.7, pcvr=0.3 - i * 0.02,
                        source_channel="ES_KNN", cosine_sim=0.8, is_cold_item=(i >= 6))
        for i in range(10)
    ]
    layer = DecisionLayer(seed=42)
    selected = layer.select(cands, policy=policy, limit=6, bandit_arms={c.sku_id: (1.0, 1.0) for c in cands})
    assert len(selected) == 6
    shop1_count = sum(1 for x in selected if x.shop_id == "shop_1")
    assert shop1_count <= 2
    assert all(x.rank == idx + 1 for idx, x in enumerate(selected))


def test_ab_router_deterministic_consistent_hashing():
    from app.ml.ab_router import assign_variant

    v1 = assign_variant("exp_home_1", "user:123", traffic_split_pct=20)
    v2 = assign_variant("exp_home_1", "user:123", traffic_split_pct=20)
    assert v1 == v2
    assert v1 in ("A", "B")
    assert assign_variant("exp_home_1", "user:123", traffic_split_pct=0) == "A"
    assert assign_variant("exp_home_1", "user:123", traffic_split_pct=100) == "B"
