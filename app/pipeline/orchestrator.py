from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np

from app.ml.ab_router import assign_variant
from app.ml.embedder import compute_session_vector
from app.ml.features import build_feature_vector
from app.ml.model_loader import OnnxRankerHolder
from app.pipeline.decision import (
    DecisionLayer,
    DecisionPolicy,
    RankedCandidate,
    SelectedItem,
)
from app.storage.redis_repo import RedisRepo


class RecommendationOrchestrator:
    def __init__(
        self,
        redis_repo: RedisRepo,
        es_repo: Any | None,
        control_plane: Any,
        ranker: OnnxRankerHolder,
        decision_layer: DecisionLayer | None = None,
    ) -> None:
        self.redis_repo = redis_repo
        self.es_repo = es_repo
        self.control_plane = control_plane
        self.ranker = ranker
        self.decision_layer = decision_layer or DecisionLayer()

    async def _get_policy(self, placement: str) -> DecisionPolicy:
        cached = await self.redis_repo.get_cached_policy(placement)
        if not cached:
            cached = await self.control_plane.get_policy(placement)
            await self.redis_repo.set_cached_policy(placement, cached)
        return DecisionPolicy(
            placement=placement,
            max_per_shop=int(cached.get("max_per_shop", 2)),
            max_per_category=int(cached.get("max_per_category", 4)),
            bandit_explore_ratio=float(cached.get("bandit_explore_ratio", 0.15)),
            min_stock_threshold=int(cached.get("min_stock_threshold", 1)),
            enable_uplift_voucher=bool(cached.get("enable_uplift_voucher", True)),
        )

    async def recommend(
        self,
        *,
        placement: str,
        actor_id: str | None,
        user_id: str | None,
        seed_sku: str | None = None,
        cart_skus: list[str] | None = None,
        category_id: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> dict[str, Any]:
        placement = placement.upper()
        fallback_used = False
        cart_set = set(cart_skus or [])
        exclude_skus = set(cart_set)
        if seed_sku:
            exclude_skus.add(seed_sku)

        policy = await self._get_policy(placement)
        running_exp = await self.control_plane.get_running_experiment(placement)
        exp_id = running_exp["experiment_id"] if running_exp else None
        variant = assign_variant(exp_id, actor_id, int(running_exp["traffic_split_pct"])) if running_exp else "A"

        session_events = await self.redis_repo.get_session_events(actor_id, limit=20) if actor_id else []
        user_profile = await self.redis_repo.get_user_profile(user_id) if user_id else {}
        bought_skus = await self.redis_repo.get_bought_skus(user_id) if user_id else set()
        exclude_skus.update(bought_skus)

        session_skus = [str(e["sku_id"]) for e in session_events if e.get("sku_id")]
        session_cat_counts: dict[str, int] = {}
        last_click_cat = session_events[0].get("category_id") if session_events else None
        if session_skus:
            sess_feats = await self.redis_repo.get_items_features(session_skus[:10])
            for idx_s, ev in enumerate(session_events[:10]):
                ev_sku = str(ev.get("sku_id") or "")
                ev_cat = ev.get("category_id") or (sess_feats.get(ev_sku) or {}).get("category_id")
                if ev_cat:
                    session_cat_counts[str(ev_cat)] = session_cat_counts.get(str(ev_cat), 0) + max(1, 5 - idx_s)
                    if idx_s == 0 and not last_click_cat:
                        last_click_cat = str(ev_cat)

        preferred_cats = [
            c.strip()
            for c in str(user_profile.get("preferred_categories") or "").split(",")
            if c.strip()
        ]
        for idx_p, p_cat in enumerate(preferred_cats[:5]):
            session_cat_counts[p_cat] = session_cat_counts.get(p_cat, 0) + max(2, 5 - idx_p)
            if not last_click_cat and idx_p == 0:
                last_click_cat = p_cat

        candidate_map: dict[str, dict[str, Any]] = {}

        cooccur_seeds: list[str] = []
        if placement == "PDP" and seed_sku:
            cooccur_seeds.append(seed_sku)
        elif placement == "CART" and cart_skus:
            cooccur_seeds.extend(cart_skus[:5])
        elif session_skus:
            cooccur_seeds.append(session_skus[0])

        for s_sku in cooccur_seeds:
            for co_sku, co_score in await self.redis_repo.get_cooccur_skus(s_sku, limit=50):
                if co_sku not in candidate_map:
                    candidate_map[co_sku] = {"sku_id": co_sku, "source_channel": "CO_OCCURRENCE", "co_occur_score": co_score, "cosine_sim": 0.0}
                else:
                    candidate_map[co_sku]["co_occur_score"] = max(candidate_map[co_sku]["co_occur_score"], co_score)

        if self.es_repo is not None:
            try:
                query_skus = ([seed_sku] if seed_sku else []) + session_skus[:10]
                if query_skus:
                    docs = await self.es_repo.get_items_by_skus(query_skus)
                    vecs = [docs[s].get("embedding") or docs[s].get("embedding_vector") for s in query_skus if s in docs and (docs[s].get("embedding") or docs[s].get("embedding_vector"))]
                    session_vec = compute_session_vector(vecs)
                    if session_vec is not None:
                        knn_hits = await self.es_repo.knn_search(session_vec, k=150, num_candidates=300, category_id=category_id)
                        for h in knn_hits:
                            sku = str(h["sku_id"])
                            if sku not in candidate_map:
                                candidate_map[sku] = {"sku_id": sku, "source_channel": "ES_KNN", "cosine_sim": float(h.get("_score", 0.0)), "co_occur_score": 0.0, "es_doc": h}
                            else:
                                candidate_map[sku]["cosine_sim"] = max(candidate_map[sku]["cosine_sim"], float(h.get("_score", 0.0)))
                                candidate_map[sku]["es_doc"] = h
            except Exception:
                fallback_used = True

        if preferred_cats and not category_id and self.es_repo is not None:
            try:
                for p_cat in preferred_cats[:5]:
                    for h in await self.es_repo.list_active_items(limit=15, category_id=p_cat):
                        sku = str(h["sku_id"])
                        if sku not in candidate_map:
                            candidate_map[sku] = {
                                "sku_id": sku,
                                "source_channel": "ONBOARDING_PREF",
                                "cosine_sim": 0.72,
                                "co_occur_score": 0.0,
                                "es_doc": h,
                            }
            except Exception:
                fallback_used = True

        related_cat_map: dict[str, list[str]] = {
            "01a2b6fa-04b3-741d-b2a3-803607e45444": [
                "01a2b6fa-391d-76eb-a13b-4dedc6a7e162",
                "01a2b6f9-d020-746e-900a-dbcb13d2021b",
                "01a2b6f9-6d91-72db-b86a-2a3b19e7e469",
            ],
            "01a2b6f9-d020-746e-900a-dbcb13d2021b": [
                "01a2b6fa-391d-76eb-a13b-4dedc6a7e162",
                "01a2b6fa-04b3-741d-b2a3-803607e45444",
                "01a2b6f9-6d91-72db-b86a-2a3b19e7e469",
            ],
            "01a2b6f9-6d91-72db-b86a-2a3b19e7e469": [
                "01a2b6fa-391d-76eb-a13b-4dedc6a7e162",
                "01a2b6fa-04b3-741d-b2a3-803607e45444",
                "01a2b6f9-d020-746e-900a-dbcb13d2021b",
            ],
            "01a2b6fa-391d-76eb-a13b-4dedc6a7e162": [
                "01a2b6f9-d020-746e-900a-dbcb13d2021b",
                "01a2b6fa-04b3-741d-b2a3-803607e45444",
                "01a2b6f9-6d91-72db-b86a-2a3b19e7e469",
            ],
            "01a2b6fa-26bd-712f-bde6-3384789d1cf0": [
                "01a2b6fa-391d-76eb-a13b-4dedc6a7e162",
            ],
            "cat-fashion-men": ["cat-sports", "cat-fashion-women"],
            "cat-fashion-women": ["cat-beauty", "cat-fashion-men"],
            "cat-beauty": ["cat-fashion-women"],
            "cat-sports": ["cat-fashion-men"],
        }
        related_cats = set(related_cat_map.get(last_click_cat or "", []))
        if last_click_cat and self.es_repo is not None:
            try:
                for h in await self.es_repo.list_active_items(limit=20, category_id=last_click_cat):
                    sku = str(h["sku_id"])
                    if sku not in candidate_map:
                        candidate_map[sku] = {
                            "sku_id": sku,
                            "source_channel": "SESSION_KNN",
                            "cosine_sim": 0.78,
                            "co_occur_score": 0.0,
                            "es_doc": h,
                        }
                for r_cat in related_cats:
                    for h in await self.es_repo.list_active_items(limit=10, category_id=r_cat):
                        sku = str(h["sku_id"])
                        if sku not in candidate_map:
                            candidate_map[sku] = {
                                "sku_id": sku,
                                "source_channel": "CO_OCCUR",
                                "cosine_sim": 0.56,
                                "co_occur_score": 1.5,
                                "es_doc": h,
                            }
            except Exception:
                fallback_used = True

        scope = f"cat:{category_id}" if category_id else "global"
        trending = await self.redis_repo.get_trending(scope, limit=100)
        if not trending and scope != "global":
            trending = await self.redis_repo.get_trending("global", limit=100)
        for t_sku, _ in trending:
            if t_sku not in candidate_map:
                candidate_map[t_sku] = {"sku_id": t_sku, "source_channel": "TRENDING", "cosine_sim": 0.0, "co_occur_score": 0.0}

        if not candidate_map and self.es_repo is not None:
            try:
                for h in await self.es_repo.list_active_items(limit=100, category_id=category_id):
                    sku = str(h["sku_id"])
                    candidate_map[sku] = {"sku_id": sku, "source_channel": "TRENDING", "cosine_sim": 0.0, "co_occur_score": 0.0, "es_doc": h}
                fallback_used = True
            except Exception:
                fallback_used = True

        raw_skus = [s for s in candidate_map if s not in exclude_skus]
        in_stock_set = await self.redis_repo.filter_in_stock(raw_skus, default_if_unknown=True)
        filtered_skus = [s for s in raw_skus if s in in_stock_set]

        if not filtered_skus:
            return {
                "data": {"placement": placement, "items": [], "fallback_used": fallback_used},
                "meta": {"experiment_id": exp_id, "variant": variant, "model_version": self.ranker.active_version(placement)},
            }

        item_feats = await self.redis_repo.get_items_features(filtered_skus)
        bandit_arms = await self.redis_repo.get_bandit_arms_batch(filtered_skus)

        now = datetime.now(UTC)
        hour_utc = now.hour
        is_weekend = 1 if now.weekday() >= 5 else 0

        feat_rows: list[np.ndarray] = []
        meta_rows: list[dict[str, Any]] = []

        for sku in filtered_skus:
            cand = candidate_map[sku]
            es_doc = cand.get("es_doc") or {}
            rf = item_feats.get(sku) or {}
            merged = {
                "sku_id": sku,
                "product_id": rf.get("product_id") or es_doc.get("product_id") or sku,
                "shop_id": rf.get("shop_id") or es_doc.get("shop_id") or "shop_default",
                "category_id": rf.get("category_id") or es_doc.get("category_id") or "cat_general",
                "title": rf.get("title") or es_doc.get("title") or sku,
                "image_url": rf.get("image_url") or es_doc.get("image_url") or "",
                "price_vnd": int(float(rf.get("price_vnd") or es_doc.get("price_vnd") or 0)),
                "original_price_vnd": int(float(rf.get("original_price_vnd") or es_doc.get("original_price_vnd") or 0)),
                "discount_pct": float(rf.get("discount_pct") or es_doc.get("discount_pct") or 0.0),
                "rating_avg": float(rf.get("rating_avg") or es_doc.get("rating_avg") or 4.5),
                "cvr_7d": float(rf.get("cvr_7d") or 0.02),
            }
            if category_id and merged["category_id"] != category_id:
                continue
            vec = build_feature_vector(
                user_profile=user_profile,
                item_feat=merged,
                cosine_sim_session=float(cand.get("cosine_sim", 0.0)),
                last_click_category=last_click_cat,
                co_occur_score=float(cand.get("co_occur_score", 0.0)),
                shop_affinity_score=0.0,
                placement=placement,
                hour_utc=hour_utc,
                is_weekend=is_weekend,
            )
            feat_rows.append(vec)
            meta_rows.append({**merged, "source_channel": cand["source_channel"], "cosine_sim": cand["cosine_sim"], "co_occur_score": cand["co_occur_score"]})

        if not feat_rows:
            return {
                "data": {"placement": placement, "items": [], "fallback_used": fallback_used},
                "meta": {"experiment_id": exp_id, "variant": variant, "model_version": self.ranker.active_version(placement)},
            }

        X = np.vstack(feat_rows)
        pcvrs = self.ranker.predict_pcvr(placement, X)

        total_sess_cat_w = sum(session_cat_counts.values()) or 1
        ranked_cands: list[RankedCandidate] = []
        for meta, pcvr in zip(meta_rows, pcvrs):
            a, b = bandit_arms.get(meta["sku_id"], (1.0, 1.0))
            cat_aff = session_cat_counts.get(meta["category_id"], 0) / total_sess_cat_w if session_cat_counts else 0.0
            same_cat_boost = 1.25 if (last_click_cat and meta["category_id"] == last_click_cat) else 0.0
            related_cat_boost = 0.65 if (meta["category_id"] in related_cats) else 0.0
            knn_boost = 0.55 * float(meta["cosine_sim"]) if float(meta["cosine_sim"]) >= 0.35 else 0.0
            personal_weight = 1.0 + same_cat_boost + related_cat_boost + 0.6 * cat_aff + knn_boost
            ranked_cands.append(
                RankedCandidate(
                    sku_id=meta["sku_id"],
                    product_id=meta["product_id"],
                    shop_id=meta["shop_id"],
                    category_id=meta["category_id"],
                    title=meta["title"],
                    image_url=meta["image_url"],
                    price_vnd=meta["price_vnd"],
                    original_price_vnd=meta["original_price_vnd"],
                    discount_pct=meta["discount_pct"],
                    rating_avg=meta["rating_avg"],
                    pcvr=float(pcvr),
                    source_channel=meta["source_channel"],
                    cosine_sim=float(meta["cosine_sim"]),
                    co_occur_score=float(meta["co_occur_score"]),
                    is_cold_item=(a + b) <= 6.0,
                    strategic_weight=personal_weight,
                )
            )

        selected: list[SelectedItem] = self.decision_layer.select(ranked_cands, policy=policy, limit=limit + offset, bandit_arms=bandit_arms)
        sliced = selected[offset : offset + limit]

        items_json = [
            {
                "sku_id": it.sku_id,
                "product_id": it.product_id,
                "shop_id": it.shop_id,
                "category_id": it.category_id,
                "title": it.title,
                "image_url": it.image_url,
                "price_vnd": it.price_vnd,
                "original_price_vnd": it.original_price_vnd,
                "discount_pct": it.discount_pct,
                "rating_avg": it.rating_avg,
                "rank": idx,
                "score": it.score,
                "reason_code": it.reason_code,
                "reason_label": it.reason_label,
                "source_channel": it.source_channel,
                "voucher_hint": it.voucher_hint,
            }
            for idx, it in enumerate(sliced, start=1)
        ]

        return {
            "data": {"placement": placement, "items": items_json, "fallback_used": fallback_used},
            "meta": {"experiment_id": exp_id, "variant": variant, "model_version": self.ranker.active_version(placement)},
        }
