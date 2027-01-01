#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
import time
import uuid
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.ml.features import FEATURE_NAMES
from app.ml.model_loader import OnnxRankerHolder
from app.workers.trainer_worker import train_and_export_onnx

KONG_BASE = "http://127.0.0.1:8888"
ES_BASE = "http://127.0.0.1:9200"

CATEGORY_NAMES = {
    "01a2b6fa-391d-76eb-a13b-4dedc6a7e162": "Phụ kiện & Gaming Gear",
    "01a2b6fa-26bd-712f-bde6-3384789d1cf0": "Điện gia dụng bếp",
    "01a2b6fa-04b3-741d-b2a3-803607e45444": "Âm thanh & Loa",
    "01a2b6f9-d020-746e-900a-dbcb13d2021b": "Laptop & Máy tính",
    "01a2b6f9-6d91-72db-b86a-2a3b19e7e469": "Điện thoại & Tablet",
    "cat-fashion-men": "Thời trang Nam",
    "cat-fashion-women": "Thời trang Nữ",
    "cat-beauty": "Mỹ phẩm & Làm đẹp",
    "cat-books": "Sách & Văn phòng phẩm",
    "cat-sports": "Thể thao & Dã ngoại",
}


def http_json(url: str, method: str = "GET", payload: Any = None, headers: dict[str, str] | None = None):
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=20) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        ms = round((time.perf_counter() - t0) * 1000, 1)
        return resp.status, body, ms


def fetch_es_catalog():
    _, body, _ = http_json(
        f"{ES_BASE}/taca_rec_items_v1/_search",
        method="POST",
        payload={"size": 500, "_source": ["sku_id", "title", "category_id", "price", "image_url"]},
    )
    hits = body.get("hits", {}).get("hits", [])
    by_cat: dict[str, list[dict[str, Any]]] = {}
    all_items: dict[str, dict[str, Any]] = {}
    for h in hits:
        src = h["_source"]
        sku = src["sku_id"]
        cat = src.get("category_id", "unknown")
        all_items[sku] = src
        by_cat.setdefault(cat, []).append(src)
    return all_items, by_cat


def inject_live_120_users_batch(all_items: dict, by_cat: dict) -> dict[str, Any]:
    """Inject 120 realistic users (12 per category) via live Kong Gateway telemetry batches + drift demo user."""
    ts = int(time.time())
    cats = list(CATEGORY_NAMES.keys())
    rng = np.random.default_rng(2027)
    total_events_sent = 0
    total_users = 120
    t0 = time.perf_counter()

    sampled_evals = []
    for u_idx in range(1, total_users + 1):
        cat_id = cats[(u_idx - 1) % len(cats)]
        cat_items = by_cat.get(cat_id, [])
        uid = f"yr_user_{u_idx:03d}_{ts}"
        dev = f"yr_dev_{u_idx:03d}_{ts}"

        n_pick = min(4, len(cat_items))
        picked_idx = rng.choice(len(cat_items), size=n_pick, replace=False)
        events = []
        for idx_i in picked_idx:
            it = cat_items[int(idx_i)]
            events.append({
                "event_id": f"yr-{uuid.uuid4().hex[:12]}",
                "event_type": "VIEW_PDP",
                "sku_id": it["sku_id"],
                "product_id": it["sku_id"],
                "category_id": cat_id,
                "placement": "HOME",
            })
            events.append({
                "event_id": f"yr-{uuid.uuid4().hex[:12]}",
                "event_type": "CLICK",
                "sku_id": it["sku_id"],
                "product_id": it["sku_id"],
                "category_id": cat_id,
                "placement": "HOME",
            })
        cart_item = cat_items[int(picked_idx[0])]
        events.append({
            "event_id": f"yr-{uuid.uuid4().hex[:12]}",
            "event_type": "ADD_TO_CART",
            "sku_id": cart_item["sku_id"],
            "product_id": cart_item["sku_id"],
            "category_id": cat_id,
            "placement": "PDP",
        })

        http_json(
            f"{KONG_BASE}/api/v1/telemetry/events",
            method="POST",
            payload={"events": events},
            headers={"X-Device-ID": dev, "X-User-ID": uid},
        )
        total_events_sent += len(events)

        if u_idx <= 20:
            _, raw, ms = http_json(
                f"{KONG_BASE}/api/v1/recommendations?placement=HOME&limit=6",
                method="GET",
                headers={"X-Device-ID": dev, "X-User-ID": uid},
            )
            recs = raw.get("data", raw).get("items", [])
            hits = sum(1 for r in recs if all_items.get(r["sku_id"], {}).get("category_id") == cat_id)
            top1_match = bool(recs and all_items.get(recs[0]["sku_id"], {}).get("category_id") == cat_id)
            sampled_evals.append({
                "user_id": uid,
                "category_name": CATEGORY_NAMES[cat_id],
                "hits_at_6": hits,
                "top1_match": top1_match,
                "latency_ms": ms,
                "top3": [r.get("title") for r in recs[:3]],
            })

    # Concept Drift Live User: Month 1 (Laptop) -> Month 12 (Sports)
    drift_dev_m1 = "live-year-drift-m1-laptop"
    drift_dev_m12 = "live-year-drift-m12-sports"
    laptop_cat = "01a2b6f9-d020-746e-900a-dbcb13d2021b"
    sports_cat = "cat-sports"

    lap_events = []
    for it in by_cat[laptop_cat][:3]:
        for et in ("VIEW_PDP", "CLICK"):
            lap_events.append({
                "event_id": f"dr1-{uuid.uuid4().hex[:10]}",
                "event_type": et,
                "sku_id": it["sku_id"],
                "product_id": it["sku_id"],
                "category_id": laptop_cat,
                "placement": "HOME",
            })
    http_json(f"{KONG_BASE}/api/v1/telemetry/events", method="POST", payload={"events": lap_events}, headers={"X-Device-ID": drift_dev_m1})
    http_json(f"{KONG_BASE}/api/v1/telemetry/events", method="POST", payload={"events": [dict(e, event_id=f"dr1b-{uuid.uuid4().hex[:10]}") for e in lap_events]}, headers={"X-Device-ID": drift_dev_m12})

    _, m1_raw, _ = http_json(f"{KONG_BASE}/api/v1/recommendations?placement=HOME&limit=6", headers={"X-Device-ID": drift_dev_m1})
    m1_recs = m1_raw.get("data", m1_raw).get("items", [])

    sp_events = []
    for it in by_cat[sports_cat][:4]:
        for et in ("VIEW_PDP", "CLICK", "ADD_TO_CART"):
            sp_events.append({
                "event_id": f"dr12-{uuid.uuid4().hex[:10]}",
                "event_type": et,
                "sku_id": it["sku_id"],
                "product_id": it["sku_id"],
                "category_id": sports_cat,
                "placement": "HOME",
            })
    http_json(f"{KONG_BASE}/api/v1/telemetry/events", method="POST", payload={"events": sp_events}, headers={"X-Device-ID": drift_dev_m12})
    _, m12_raw, _ = http_json(f"{KONG_BASE}/api/v1/recommendations?placement=HOME&limit=6", headers={"X-Device-ID": drift_dev_m12})
    m12_recs = m12_raw.get("data", m12_raw).get("items", [])

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "total_users_injected": total_users,
        "total_events_injected": total_events_sent,
        "injection_duration_sec": elapsed,
        "sampled_20_users_top1_accuracy": round(sum(1 for e in sampled_evals if e["top1_match"]) / max(len(sampled_evals), 1), 4),
        "sampled_20_users_avg_latency_ms": round(float(np.mean([e["latency_ms"] for e in sampled_evals])), 1),
        "sampled_20_users_avg_p_at_6": round(float(np.mean([e["hits_at_6"] / 6.0 for e in sampled_evals])), 4),
        "drift_demo": {
            "month1_device_id": drift_dev_m1,
            "month12_device_id": drift_dev_m12,
            "month1_top3": [r.get("title") for r in m1_recs[:3]],
            "month12_top3": [r.get("title") for r in m12_recs[:3]],
        },
        "sample_users": sampled_evals[:10],
    }


def generate_day_traffic(day: int, n_users: int, n_cands: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic 16-feature traffic for day (1..365) with seasonal shifts & Month-7 Concept Drift."""
    n = n_users * n_cands
    X = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)

    X[:, 0] = rng.uniform(150_000, 3_000_000, size=n)
    X[:, 1] = rng.uniform(0.1, 0.95, size=n)
    X[:, 2] = rng.integers(0, 40, size=n)
    X[:, 3] = rng.beta(1.5, 3.0, size=n)
    X[:, 4] = rng.uniform(80_000, 6_000_000, size=n)
    X[:, 5] = rng.uniform(0.0, 0.45, size=n)
    X[:, 6] = rng.uniform(3.6, 5.0, size=n)
    X[:, 7] = rng.beta(1.5, 20.0, size=n)
    X[:, 8] = rng.beta(2.0, 3.0, size=n)
    X[:, 9] = np.clip(X[:, 4] / np.maximum(X[:, 0], 1.0), 0.05, 8.0)
    X[:, 10] = (rng.random(n) < 0.28).astype(np.float32)
    X[:, 11] = rng.beta(1.2, 4.0, size=n)
    X[:, 12] = rng.beta(1.2, 4.5, size=n)
    X[:, 13] = rng.integers(0, 3, size=n)
    X[:, 14] = rng.integers(0, 6, size=n)
    X[:, 15] = float(1 if (day % 7) in (6, 0) else 0)

    if day <= 90:
        logit = (
            -1.95
            + 2.1 * X[:, 3]
            + 1.35 * X[:, 10]
            + 1.25 * X[:, 8]
            + 0.65 * (X[:, 6] - 4.2)
            + 0.55 * X[:, 11]
            - 0.35 * np.log1p(X[:, 9]) * X[:, 1]
        )
    elif day <= 180:
        logit = (
            -2.05
            + 1.8 * X[:, 3]
            + 1.55 * X[:, 10]
            + 1.85 * X[:, 8]
            + 1.15 * X[:, 11]
            + 0.90 * X[:, 5]
            + 0.45 * X[:, 12]
            - 0.45 * np.log1p(X[:, 9]) * X[:, 1]
        )
    elif day <= 270:
        logit = (
            -2.20
            + 2.85 * X[:, 5] * (0.5 + X[:, 1])
            + 2.30 * X[:, 11]
            + 1.95 * X[:, 12]
            + 1.40 * X[:, 8] * X[:, 10]
            + 4.50 * X[:, 7]
            - 1.35 * np.log1p(X[:, 9])
            - 0.60 * (X[:, 3] < 0.2).astype(np.float32)
        )
    else:
        logit = (
            -2.25
            + 2.40 * X[:, 8] * (0.6 + X[:, 10])
            + 2.50 * X[:, 5] * (1.0 + 0.4 * X[:, 15])
            + 2.20 * X[:, 11]
            + 1.75 * X[:, 12]
            + 1.45 * X[:, 3]
            + 5.00 * X[:, 7]
            - 1.10 * np.log1p(X[:, 9]) * X[:, 1]
        )

    probs = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.random(n) < probs).astype(np.int32)
    return X, y


def ndcg_at_k(y_true_sorted: np.ndarray, k: int = 6) -> float:
    rel = y_true_sorted[:k]
    if rel.sum() == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, len(rel) + 2))
    dcg = float(np.sum(rel * discounts))
    ideal = np.sort(y_true_sorted)[::-1][:k]
    idcg = float(np.sum(ideal * discounts))
    return dcg / idcg if idcg > 0 else 0.0


def run_one_year_simulation(
    days: int = 365,
    users_per_day: int = 200,
    candidates_per_user: int = 15,
    top_k: int = 6,
    seed: int = 2027,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    art_dir = REPO_ROOT / "artifacts" / "simulator_1year"
    art_dir.mkdir(parents=True, exist_ok=True)

    rolling_holder = OnnxRankerHolder()
    static_holder = OnnxRankerHolder()
    static_frozen = False

    window_X: list[np.ndarray] = []
    window_y: list[np.ndarray] = []
    WINDOW_DAYS = 75

    daily_records: list[dict[str, Any]] = []
    monthly_records: list[dict[str, Any]] = []
    last_val_auc = 0.50
    retrain_count = 0
    total_impressions_year = 0

    month_boundaries = [30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 365]
    month_labels = [
        "Tháng 1 (Q1 Cold-Start)",
        "Tháng 2 (Q1 Ramp-Up)",
        "Tháng 3 (Q1 Mature)",
        "Tháng 4 (Q2 Shift)",
        "Tháng 5 (Q2 Optimize)",
        "Tháng 6 (Q2 Peak)",
        "Tháng 7 (Q3 DRIFT!)",
        "Tháng 8 (Q3 Adapt)",
        "Tháng 9 (Q3 Recovered)",
        "Tháng 10 (Q4 Pre-Peak)",
        "Tháng 11 (Q4 Mega Sale)",
        "Tháng 12 (Q4 Year-End)",
    ]

    cur_month_idx = 0
    m_base_hits = m_static_hits = m_roll_hits = m_impr = 0
    m_base_ndcg: list[float] = []
    m_static_ndcg: list[float] = []
    m_roll_ndcg: list[float] = []
    m_retrain_auc = last_val_auc

    t0 = time.perf_counter()

    for day in range(1, days + 1):
        day_X, day_y = generate_day_traffic(day, users_per_day, candidates_per_user, rng)
        day_y_2d = day_y.reshape(users_per_day, candidates_per_user)

        roll_scores_all = rolling_holder.predict_pcvr("HOME", day_X).reshape(users_per_day, candidates_per_user)
        static_scores_all = static_holder.predict_pcvr("HOME", day_X).reshape(users_per_day, candidates_per_user)

        b_hits = s_hits = r_hits = 0
        b_ndcgs = []
        s_ndcgs = []
        r_ndcgs = []

        for u in range(users_per_day):
            cy = day_y_2d[u]
            b_idx = rng.choice(candidates_per_user, size=top_k, replace=False)
            b_hits += int(cy[b_idx].sum())
            b_ndcgs.append(ndcg_at_k(cy[b_idx], top_k))

            s_idx = np.argsort(-static_scores_all[u])[:top_k]
            s_hits += int(cy[s_idx].sum())
            s_ndcgs.append(ndcg_at_k(cy[s_idx], top_k))

            r_idx = np.argsort(-roll_scores_all[u])[:top_k]
            r_hits += int(cy[r_idx].sum())
            r_ndcgs.append(ndcg_at_k(cy[r_idx], top_k))

        day_impr = users_per_day * top_k
        total_impressions_year += day_impr

        m_base_hits += b_hits
        m_static_hits += s_hits
        m_roll_hits += r_hits
        m_impr += day_impr
        m_base_ndcg.extend(b_ndcgs)
        m_static_ndcg.extend(s_ndcgs)
        m_roll_ndcg.extend(r_ndcgs)

        sample_n = min(1500, len(day_X))
        idx_s = rng.choice(len(day_X), size=sample_n, replace=False)
        window_X.append(day_X[idx_s])
        window_y.append(day_y[idx_s])
        if len(window_X) > WINDOW_DAYS:
            window_X.pop(0)
            window_y.pop(0)

        retrained = False
        if day in (7, 15) or day in month_boundaries or (day > 180 and day in (195, 225, 255, 285, 315, 345)):
            X_buf = np.vstack(window_X)
            y_buf = np.concatenate(window_y)
            n_rounds = 35 if day < 60 else (60 if day < 180 else 85)
            model_ver = f"lgbm_day_{day:03d}"
            model_path = art_dir / f"{model_ver}.onnx"
            metrics = train_and_export_onnx(X_buf, y_buf, out_path=model_path, num_boost_round=n_rounds, seed=seed + day)
            rolling_holder.load_local("GLOBAL", model_ver, model_path)
            last_val_auc = metrics["val_auc"]
            m_retrain_auc = last_val_auc
            retrain_count += 1
            retrained = True

            if day == 30 and not static_frozen:
                static_holder.load_local("GLOBAL", "lgbm_static_m01", model_path)
                static_frozen = True

        daily_records.append({
            "day": day,
            "month": cur_month_idx + 1,
            "baseline_ctr": round(b_hits / day_impr, 4),
            "static_v1_ctr": round(s_hits / day_impr, 4),
            "rolling_ai_ctr": round(r_hits / day_impr, 4),
            "retrained": retrained,
            "active_model": rolling_holder.active_version("HOME"),
        })

        if day == month_boundaries[cur_month_idx]:
            b_ctr = m_base_hits / m_impr
            s_ctr = m_static_hits / m_impr
            r_ctr = m_roll_hits / m_impr
            lift_vs_base = ((r_ctr - b_ctr) / max(b_ctr, 1e-6)) * 100.0
            lift_vs_static = ((r_ctr - s_ctr) / max(s_ctr, 1e-6)) * 100.0
            monthly_records.append({
                "month": cur_month_idx + 1,
                "label": month_labels[cur_month_idx],
                "end_day": day,
                "cumulative_samples": day * users_per_day * candidates_per_user,
                "baseline_ctr": round(b_ctr, 4),
                "static_v1_ctr": round(s_ctr, 4),
                "rolling_ai_ctr": round(r_ctr, 4),
                "lift_vs_baseline_pct": round(lift_vs_base, 2),
                "lift_vs_static_pct": round(lift_vs_static, 2),
                "baseline_ndcg6": round(float(np.mean(m_base_ndcg)), 4),
                "static_ndcg6": round(float(np.mean(m_static_ndcg)), 4),
                "rolling_ndcg6": round(float(np.mean(m_roll_ndcg)), 4),
                "val_auc": round(m_retrain_auc, 4),
                "active_model": rolling_holder.active_version("HOME"),
            })
            cur_month_idx += 1
            m_base_hits = m_static_hits = m_roll_hits = m_impr = 0
            m_base_ndcg, m_static_ndcg, m_roll_ndcg = [], [], []

    elapsed = round(time.perf_counter() - t0, 2)
    avg_base = float(np.mean([m["baseline_ctr"] for m in monthly_records]))
    avg_static = float(np.mean([m["static_v1_ctr"] for m in monthly_records]))
    avg_roll = float(np.mean([m["rolling_ai_ctr"] for m in monthly_records]))

    q3_q4_static = float(np.mean([m["static_v1_ctr"] for m in monthly_records[6:]]))
    q3_q4_roll = float(np.mean([m["rolling_ai_ctr"] for m in monthly_records[6:]]))
    post_drift_gain_pct = round(((q3_q4_roll - q3_q4_static) / max(q3_q4_static, 1e-6)) * 100.0, 2)

    return {
        "simulation_config": {
            "days": days,
            "months": 12,
            "users_per_day": users_per_day,
            "candidates_per_user": candidates_per_user,
            "top_k": top_k,
            "total_candidate_evaluations": days * users_per_day * candidates_per_user,
            "total_impressions_served": total_impressions_year,
            "total_retrains_executed": retrain_count,
            "sliding_window_days": WINDOW_DAYS,
            "drift_injected_at_day": 181,
            "runtime_sec": elapsed,
        },
        "yearly_summary": {
            "avg_baseline_ctr": round(avg_base, 4),
            "avg_static_v1_ctr": round(avg_static, 4),
            "avg_rolling_ai_ctr": round(avg_roll, 4),
            "yearly_lift_vs_baseline_pct": round(((avg_roll - avg_base) / max(avg_base, 1e-6)) * 100.0, 2),
            "yearly_lift_vs_static_pct": round(((avg_roll - avg_static) / max(avg_static, 1e-6)) * 100.0, 2),
            "post_drift_h2_lift_vs_static_pct": post_drift_gain_pct,
            "month1_rolling_ctr": monthly_records[0]["rolling_ai_ctr"],
            "month12_rolling_ctr": monthly_records[-1]["rolling_ai_ctr"],
            "month12_val_auc": monthly_records[-1]["val_auc"],
            "final_model_version": monthly_records[-1]["active_model"],
        },
        "monthly_metrics": monthly_records,
        "daily_sample": daily_records[::5],
    }


def main():
    print("=== PHASE 1: Live Batch Injection (120 Users + Concept Drift User) ===")
    all_items, by_cat = fetch_es_catalog()
    live_batch = inject_live_120_users_batch(all_items, by_cat)
    print(f"Injected {live_batch['total_users_injected']} users / {live_batch['total_events_injected']} live telemetry events in {live_batch['injection_duration_sec']}s")
    print(f"Sampled 20 users live Top-1 Accuracy: {live_batch['sampled_20_users_top1_accuracy']*100:.1f}% | Avg Latency: {live_batch['sampled_20_users_avg_latency_ms']}ms")
    print(f"Drift Demo M1 (Laptop): {live_batch['drift_demo']['month1_top3']}")
    print(f"Drift Demo M12 (Sports): {live_batch['drift_demo']['month12_top3']}")

    print("\n=== PHASE 2: 1-Year (365-Day) Time-Travel Sandbox with Monthly ONNX Retrain ===")
    sim = run_one_year_simulation(days=365, users_per_day=200, candidates_per_user=15, top_k=6)
    s = sim["yearly_summary"]
    c = sim["simulation_config"]
    print(f"Evaluated {c['total_candidate_evaluations']:,} candidates ({c['total_retrains_executed']} ONNX retrains) in {c['runtime_sec']}s")
    print(f"1-YEAR AVG CTR -> Baseline: {s['avg_baseline_ctr']*100:.2f}% | Static v1: {s['avg_static_v1_ctr']*100:.2f}% | Self-Improving AI: {s['avg_rolling_ai_ctr']*100:.2f}%")
    print(f"LIFT vs Baseline: +{s['yearly_lift_vs_baseline_pct']:.2f}% | LIFT vs Static v1 (Full Year): +{s['yearly_lift_vs_static_pct']:.2f}% | H2 Post-Drift Gain vs Static v1: +{s['post_drift_h2_lift_vs_static_pct']:.2f}%")
    for m in sim["monthly_metrics"]:
        print(f"  M{m['month']:02d} ({m['label']:<23}) | Base={m['baseline_ctr']*100:5.2f}% | Static={m['static_v1_ctr']*100:5.2f}% | RollingAI={m['rolling_ai_ctr']*100:5.2f}% | LiftBase=+{m['lift_vs_baseline_pct']:5.1f}% | LiftStatic={m['lift_vs_static_pct']:+5.1f}% | AUC={m['val_auc']:.4f}")

    full_report = {
        "generated_at": int(time.time()),
        "catalog_total_products": len(all_items),
        "catalog_total_categories": len(by_cat),
        "live_batch_injection": live_batch,
        "one_year_time_travel": sim,
    }
    out_file = REPO_ROOT / "artifacts" / "qa-proof" / "one_year_time_travel.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full 1-year report to {out_file}")


if __name__ == "__main__":
    main()
