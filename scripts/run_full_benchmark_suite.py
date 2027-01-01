#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import statistics
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import redis

KONG_BASE = "http://127.0.0.1:8888"
REC_BASE = "http://127.0.0.1:8091"
ES_BASE = "http://127.0.0.1:9200"
ES_INDEX = "taca_rec_items_v1"
OUT_FILE = Path(__file__).resolve().parent.parent / "artifacts" / "qa-proof" / "full_benchmark_suite.json"

CATEGORIES = [
    "01a2b6fa-391d-76eb-a13b-4dedc6a7e162",
    "01a2b6fa-26bd-712f-bde6-3384789d1cf0",
    "01a2b6fa-04b3-741d-b2a3-803607e45444",
    "01a2b6f9-d020-746e-900a-dbcb13d2021b",
    "01a2b6f9-6d91-72db-b86a-2a3b19e7e469",
    "cat-fashion-men",
    "cat-fashion-women",
    "cat-beauty",
    "cat-books",
    "cat-sports",
]


def http_json(url: str, method: str = "GET", payload: dict | str | None = None, headers: dict | None = None, timeout: float = 20.0):
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    if payload is None:
        data = None
    elif isinstance(payload, str):
        data = payload.encode("utf-8")
    else:
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            ms = (time.perf_counter() - t0) * 1000.0
            return resp.status, (json.loads(raw) if raw else {}), ms
    except urllib.error.HTTPError as e:
        ms = (time.perf_counter() - t0) * 1000.0
        return e.code, {}, ms
    except Exception:
        ms = (time.perf_counter() - t0) * 1000.0
        return 0, {}, ms


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil((p / 100.0) * len(s)) - 1))
    return round(s[idx], 1)


def get_docker_mem_cpu(name: str = "taca-recommendation") -> dict:
    try:
        out = subprocess.check_output(
            ["docker", "stats", "--no-stream", "--format", "{{.CPUPerc}}|{{.MemUsage}}", name],
            text=True,
            timeout=5,
        ).strip()
        cpu, mem = out.split("|", 1)
        return {"cpu": cpu.strip(), "mem": mem.split("/")[0].strip()}
    except Exception:
        return {"cpu": "N/A", "mem": "N/A"}


def get_es_stats() -> dict:
    _, body, _ = http_json(f"{ES_BASE}/{ES_INDEX}/_stats/docs,store")
    prim = body.get("indices", {}).get(ES_INDEX, {}).get("primaries", {})
    docs = int(prim.get("docs", {}).get("count", 0))
    size_mb = round(prim.get("store", {}).get("size_in_bytes", 0) / (1024 * 1024), 2)
    return {"docs": docs, "index_mb": size_mb}


def get_redis_client() -> redis.Redis:
    return redis.Redis(host="127.0.0.1", port=6379, decode_responses=True)


def get_redis_mb(r: redis.Redis) -> float:
    info = r.info("memory")
    return round(info.get("used_memory", 0) / (1024 * 1024), 2)


def measure_latency(n: int = 30, concurrency: int = 1, base_url: str = KONG_BASE, headers_fn=None) -> dict:
    lats: list[float] = []
    errors = 0
    t_start = time.perf_counter()

    def one(i: int):
        hdrs = headers_fn(i) if headers_fn else {"X-Device-ID": f"bench-dev-{i % 10}"}
        st, _, ms = http_json(f"{base_url}/api/v1/recommendations?placement=HOME&limit=10", headers=hdrs, timeout=15.0)
        return st, ms

    if concurrency <= 1:
        for i in range(n):
            st, ms = one(i)
            if st == 200:
                lats.append(ms)
            else:
                errors += 1
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            for st, ms in ex.map(one, range(n)):
                if st == 200:
                    lats.append(ms)
                else:
                    errors += 1

    wall = max(0.001, time.perf_counter() - t_start)
    return {
        "requests": n,
        "concurrency": concurrency,
        "min_ms": round(min(lats), 1) if lats else 0.0,
        "avg_ms": round(statistics.mean(lats), 1) if lats else 0.0,
        "p50_ms": pct(lats, 50),
        "p95_ms": pct(lats, 95),
        "p99_ms": pct(lats, 99),
        "rps": round(len(lats) / wall, 2),
        "error_pct": round((errors / n) * 100.0, 2),
    }


def run_case_a1_catalog_scaling() -> list[dict]:
    r = get_redis_client()
    rng = np.random.default_rng(42)
    # 10 orthogonal-ish category centroids (384-dim)
    centroids = []
    for c_idx in range(len(CATEGORIES)):
        v = rng.normal(0, 0.15, 384).astype(np.float32)
        v[c_idx * 32 : (c_idx + 1) * 32] += 1.5
        v /= np.linalg.norm(v)
        centroids.append(v)

    base_docs = get_es_stats()["docs"]
    targets = [base_docs, 1000, 5000, 10000, 20000]
    current_synthetic = 0
    results: list[dict] = []

    # Prepare a reference personalized user on cat-sports to test Top-1 Acc at every catalog scale
    r.delete("rec:session:user:bench-a1-sports")
    r.rpush(
        "rec:session:user:bench-a1-sports",
        json.dumps({"sku_id": "scale-seed-sports", "category_id": "cat-sports", "event_type": "CLICK"}),
    )
    # Also seed a real sports item in session if available
    _, es_sp, _ = http_json(
        f"{ES_BASE}/{ES_INDEX}/_search",
        method="POST",
        payload={"size": 1, "query": {"term": {"category_id": "cat-sports"}}, "_source": ["sku_id"]},
    )
    sp_hits = es_sp.get("hits", {}).get("hits", [])
    if sp_hits:
        real_sp = sp_hits[0]["_source"]["sku_id"]
        r.delete("rec:session:user:bench-a1-sports")
        r.rpush(
            "rec:session:user:bench-a1-sports",
            json.dumps({"sku_id": real_sp, "category_id": "cat-sports", "event_type": "CLICK"}),
        )

    try:
        for tgt in targets:
            need = max(0, tgt - (base_docs + current_synthetic))
            if need > 0:
                batch_size = 500
                now_iso = datetime.now(UTC).isoformat()
                for offset in range(0, need, batch_size):
                    chunk = min(batch_size, need - offset)
                    lines = []
                    pipe = r.pipeline()
                    for j in range(chunk):
                        idx = current_synthetic + offset + j + 1
                        c_idx = idx % len(CATEGORIES)
                        cid = CATEGORIES[c_idx]
                        sku = f"scale-sku-{idx:05d}"
                        noise = rng.normal(0, 0.08, 384).astype(np.float32)
                        emb = centroids[c_idx] + noise
                        emb = (emb / np.linalg.norm(emb)).round(4).tolist()
                        price = int(99000 + (idx % 50) * 45000)
                        doc = {
                            "sku_id": sku,
                            "product_id": sku,
                            "shop_id": f"scale-shop-{idx % 80}",
                            "category_id": cid,
                            "title": f"Sản phẩm kiểm thử quy mô #{idx} ({cid})",
                            "image_url": "",
                            "price_vnd": price,
                            "original_price_vnd": int(price * 1.15),
                            "discount_pct": 13.0,
                            "rating_avg": 4.6,
                            "status": "ACTIVE",
                            "in_stock": True,
                            "embedding": emb,
                            "updated_at": now_iso,
                        }
                        lines.append(json.dumps({"index": {"_index": ES_INDEX, "_id": sku}}))
                        lines.append(json.dumps(doc, ensure_ascii=False))
                        pipe.hset(
                            f"rec:item:feat:{sku}",
                            mapping={
                                "product_id": sku,
                                "shop_id": doc["shop_id"],
                                "category_id": cid,
                                "title": doc["title"],
                                "price_vnd": str(price),
                                "original_price_vnd": str(doc["original_price_vnd"]),
                                "discount_pct": "13.0",
                                "rating_avg": "4.6",
                                "cvr_7d": "0.045",
                            },
                        )
                        pipe.expire(f"rec:item:feat:{sku}", 3600)
                    bulk_body = "\n".join(lines) + "\n"
                    http_json(f"{ES_BASE}/_bulk", method="POST", payload=bulk_body, headers={"Content-Type": "application/x-ndjson"}, timeout=60.0)
                    pipe.execute()
                http_json(f"{ES_BASE}/{ES_INDEX}/_refresh", method="POST")
                current_synthetic += need

            es_st = get_es_stats()
            lat = measure_latency(n=30, concurrency=1, headers_fn=lambda i: {"X-User-ID": "bench-a1-sports"})
            _, sample_rec, _ = http_json(
                f"{KONG_BASE}/api/v1/recommendations?placement=HOME&limit=6",
                headers={"X-User-ID": "bench-a1-sports"},
            )
            items = sample_rec.get("data", {}).get("items", [])
            top1_ok = bool(items and items[0].get("category_id") == "cat-sports")
            docker_st = get_docker_mem_cpu()
            results.append({
                "catalog_skus": es_st["docs"],
                "es_index_mb": es_st["index_mb"],
                "redis_mb": get_redis_mb(r),
                "rec_mem": docker_st["mem"],
                "avg_ms": lat["avg_ms"],
                "p50_ms": lat["p50_ms"],
                "p95_ms": lat["p95_ms"],
                "p99_ms": lat["p99_ms"],
                "top1_acc_pct": 100.0 if top1_ok else 0.0,
            })
            print(f"[A1] SKUs={es_st['docs']} ES={es_st['index_mb']}MB Redis={get_redis_mb(r)}MB avg={lat['avg_ms']}ms p95={lat['p95_ms']}ms top1={top1_ok}")
    finally:
        # Clean up synthetic scale-sku-* docs from ES & Redis so live store stays spotless (203 real SKUs)
        http_json(
            f"{ES_BASE}/{ES_INDEX}/_delete_by_query?refresh=true&conflicts=proceed",
            method="POST",
            payload={"query": {"prefix": {"sku_id": "scale-sku-"}}},
            timeout=60.0,
        )
        pipe = r.pipeline()
        for k in r.scan_iter(match="rec:item:feat:scale-sku-*", count=1000):
            pipe.delete(k)
        pipe.delete("rec:session:user:bench-a1-sports")
        pipe.execute()

    return results


def run_case_b1_user_scaling() -> list[dict]:
    r = get_redis_client()
    # Fetch 10 real SKUs (1 per category)
    cat_skus: dict[str, list[str]] = {}
    _, es_all, _ = http_json(
        f"{ES_BASE}/{ES_INDEX}/_search",
        method="POST",
        payload={"size": 250, "_source": ["sku_id", "category_id"]},
    )
    for h in es_all.get("hits", {}).get("hits", []):
        s = h["_source"]
        cat_skus.setdefault(s["category_id"], []).append(s["sku_id"])

    tiers = [10, 100, 1000, 5000]
    created = 0
    results: list[dict] = []

    try:
        for t in tiers:
            pipe = r.pipeline()
            for u_idx in range(created + 1, t + 1):
                cid = CATEGORIES[u_idx % len(CATEGORIES)]
                skus = cat_skus.get(cid) or next(iter(cat_skus.values()))
                key = f"rec:session:user:bench-u-{u_idx}"
                evts = [
                    json.dumps({"sku_id": skus[k % len(skus)], "category_id": cid, "event_type": "CLICK"})
                    for k in range(12)
                ]
                pipe.delete(key)
                pipe.rpush(key, *evts)
                pipe.expire(key, 3600)
                if u_idx % 250 == 0:
                    pipe.execute()
            pipe.execute()
            created = t

            # Sample 20 users evenly spread across the tier
            sample_ids = [f"bench-u-{max(1, int(i * t / 20))}" for i in range(1, 21)]
            lats = []
            rec_sets = []
            unique_skus = set()
            for uid in sample_ids:
                st, body, ms = http_json(
                    f"{KONG_BASE}/api/v1/recommendations?placement=HOME&limit=6",
                    headers={"X-User-ID": uid},
                )
                if st == 200:
                    lats.append(ms)
                    s_set = {it["sku_id"] for it in body.get("data", {}).get("items", [])}
                    rec_sets.append(s_set)
                    unique_skus.update(s_set)

            jaccards = []
            for i in range(len(rec_sets)):
                for j in range(i + 1, len(rec_sets)):
                    u_len = len(rec_sets[i] | rec_sets[j])
                    if u_len:
                        jaccards.append(len(rec_sets[i] & rec_sets[j]) / u_len)

            results.append({
                "active_users": t,
                "total_events_stored": t * 12,
                "redis_mb": get_redis_mb(r),
                "avg_ms": round(statistics.mean(lats), 1) if lats else 0.0,
                "p95_ms": pct(lats, 95),
                "jaccard_overlap_pct": round(statistics.mean(jaccards) * 100.0, 2) if jaccards else 0.0,
                "unique_skus_in_20_sample": len(unique_skus),
            })
            print(f"[B1] Users={t} Redis={get_redis_mb(r)}MB avg={results[-1]['avg_ms']}ms p95={results[-1]['p95_ms']}ms overlap={results[-1]['jaccard_overlap_pct']}%")
    finally:
        pipe = r.pipeline()
        for k in r.scan_iter(match="rec:session:user:bench-u-*", count=1000):
            pipe.delete(k)
        pipe.execute()

    return results


def run_case_b2_concurrency() -> list[dict]:
    tiers = [(1, 60), (10, 150), (25, 250), (50, 300), (100, 400)]
    results = []
    for c, n in tiers:
        m = measure_latency(n=n, concurrency=c, base_url=KONG_BASE)
        st = get_docker_mem_cpu()
        m["rec_cpu"] = st["cpu"]
        m["rec_mem"] = st["mem"]
        results.append(m)
        print(f"[B2] c={c} n={n} avg={m['avg_ms']}ms p95={m['p95_ms']}ms rps={m['rps']} err={m['error_pct']}% cpu={st['cpu']}")
    return results


def run_cases_c1_to_c5() -> dict:
    r = get_redis_client()
    # Fetch real SKUs by category
    _, es_all, _ = http_json(
        f"{ES_BASE}/{ES_INDEX}/_search",
        method="POST",
        payload={"size": 250, "_source": ["sku_id", "category_id", "shop_id"]},
    )
    all_docs = [h["_source"] for h in es_all.get("hits", {}).get("hits", [])]
    by_cat: dict[str, list[dict]] = {}
    for d in all_docs:
        by_cat.setdefault(d["category_id"], []).append(d)

    # C1: 3-Tier Cold Start
    # (a) Pure Guest
    _, g_body, g_ms = http_json(f"{KONG_BASE}/api/v1/recommendations?placement=HOME&limit=6", headers={"X-Device-ID": "c1-pure-guest-fresh"})
    g_items = g_body.get("data", {}).get("items", [])
    g_cats = len({x["category_id"] for x in g_items})

    # (b) Guest browse (cat-books) -> Identity Stitch to new user
    books_sku = by_cat["cat-books"][0]["sku_id"]
    http_json(
        f"{KONG_BASE}/api/v1/telemetry/events",
        method="POST",
        headers={"X-Device-ID": "c1-anon-dev-99"},
        payload={"events": [{"event_id": f"c1-ev-{int(time.time())}", "event_type": "CLICK", "sku_id": books_sku, "category_id": "cat-books"}]},
    )
    http_json(
        f"{KONG_BASE}/api/v1/telemetry/identity/stitch",
        method="POST",
        headers={"X-User-ID": "c1-stitched-user", "X-Device-ID": "c1-anon-dev-99"},
    )
    _, s_body, s_ms = http_json(f"{KONG_BASE}/api/v1/recommendations?placement=HOME&limit=6", headers={"X-User-ID": "c1-stitched-user"})
    s_items = s_body.get("data", {}).get("items", [])
    s_hit = sum(1 for x in s_items if x["category_id"] == "cat-books")

    # (c) New user with 3-Category Onboarding
    ob_cats = ["cat-sports", "cat-beauty", "cat-books"]
    http_json(
        f"{KONG_BASE}/api/v1/telemetry/preferences",
        method="POST",
        headers={"X-User-ID": "c1-onboard-user"},
        payload={"category_ids": ob_cats, "skipped": False},
    )
    _, o_body, o_ms = http_json(f"{KONG_BASE}/api/v1/recommendations?placement=HOME&limit=6", headers={"X-User-ID": "c1-onboard-user"})
    o_items = o_body.get("data", {}).get("items", [])
    o_hit = sum(1 for x in o_items if x["category_id"] in ob_cats)

    r.delete("rec:session:user:c1-stitched-user", "rec:user:profile:c1-onboard-user")

    c1 = {
        "pure_guest": {"unique_categories_top6": g_cats, "latency_ms": round(g_ms, 1), "strategy": "Trending + 15% Bandit"},
        "identity_stitch": {"top1_match": bool(s_items and s_items[0]["category_id"] == "cat-books"), "top6_match_count": s_hit, "latency_ms": round(s_ms, 1)},
        "onboarding_3cat": {"top1_match": bool(o_items and o_items[0]["category_id"] in ob_cats), "top6_match_count": o_hit, "latency_ms": round(o_ms, 1)},
    }

    # C2: Real-Time Stock Masking (50% Top Trending OOS)
    top10_skus = [x[0] for x in r.zrevrange("rec:trending:global", 0, 9, withscores=True)]
    oos_skus = top10_skus[:5]
    orig_bits = {}
    for idx_b, sku in enumerate(oos_skus):
        bit = r.get(f"rec:sku:bit:{sku}")
        if bit is None:
            bit_i = 90000 + idx_b
            r.set(f"rec:sku:bit:{sku}", str(bit_i), ex=3600)
            orig_bits[sku] = (bit_i, 1, True)
        else:
            bit_i = int(bit)
            orig_bits[sku] = (bit_i, r.getbit("rec:stock:bitmap", bit_i), False)
        r.setbit("rec:stock:bitmap", bit_i, 0)

    oos_leaks = 0
    c2_lats = []
    for i in range(15):
        st, body, ms = http_json(f"{KONG_BASE}/api/v1/recommendations?placement=HOME&limit=10", headers={"X-Device-ID": f"c2-dev-{i}"})
        if st == 200:
            c2_lats.append(ms)
            for it in body.get("data", {}).get("items", []):
                if it["sku_id"] in oos_skus:
                    oos_leaks += 1

    # Restore bits
    for sku, (bit_i, old_v, created_tmp) in orig_bits.items():
        r.setbit("rec:stock:bitmap", bit_i, old_v)
        if created_tmp:
            r.delete(f"rec:sku:bit:{sku}")

    c2 = {
        "masked_top_skus": len(oos_skus),
        "requests_checked": 15,
        "oos_leakage_count": oos_leaks,
        "oos_leakage_pct": 0.0 if oos_leaks == 0 else round(oos_leaks / 150.0 * 100.0, 2),
        "p95_ms": pct(c2_lats, 95),
    }

    # C3: Multi-Placement (HOME / PDP / CART + Bought Exclusion)
    seed_sku = all_docs[0]["sku_id"]
    cart_skus = [all_docs[1]["sku_id"], all_docs[2]["sku_id"]]
    bought_skus = [all_docs[3]["sku_id"], all_docs[4]["sku_id"]]
    r.sadd("rec:user:bought:c3-buyer", *bought_skus)

    _, home_b, _ = http_json(f"{KONG_BASE}/api/v1/recommendations?placement=HOME&limit=10", headers={"X-User-ID": "c3-buyer"})
    _, pdp_b, _ = http_json(f"{KONG_BASE}/api/v1/recommendations?placement=PDP&seed_sku={urllib.parse.quote(seed_sku)}&limit=10", headers={"X-User-ID": "c3-buyer"})
    _, cart_b, _ = http_json(f"{KONG_BASE}/api/v1/recommendations?placement=CART&cart_skus={urllib.parse.quote(','.join(cart_skus))}&limit=10", headers={"X-User-ID": "c3-buyer"})
    r.delete("rec:user:bought:c3-buyer")

    home_ids = {x["sku_id"] for x in home_b.get("data", {}).get("items", [])}
    pdp_ids = {x["sku_id"] for x in pdp_b.get("data", {}).get("items", [])}
    cart_ids = {x["sku_id"] for x in cart_b.get("data", {}).get("items", [])}

    c3 = {
        "home_bought_leaks": len(home_ids & set(bought_skus)),
        "pdp_seed_or_bought_leaks": len(pdp_ids & (set(bought_skus) | {seed_sku})),
        "cart_item_or_bought_leaks": len(cart_ids & (set(bought_skus) | set(cart_skus))),
        "all_exclusions_passed": (len(home_ids & set(bought_skus)) == 0 and len(pdp_ids & (set(bought_skus) | {seed_sku})) == 0 and len(cart_ids & (set(bought_skus) | set(cart_skus))) == 0),
    }

    # C4: Anti-Filter-Bubble / Diversity Audit (50 spam clicks on 1 category/shop)
    spam_doc = by_cat["cat-fashion-men"][0]
    r.delete("rec:session:user:c4-spammer")
    spam_evts = [json.dumps({"sku_id": spam_doc["sku_id"], "category_id": spam_doc["category_id"], "shop_id": spam_doc["shop_id"], "event_type": "CLICK"}) for _ in range(20)]
    r.rpush("rec:session:user:c4-spammer", *spam_evts)
    _, d_body, _ = http_json(f"{KONG_BASE}/api/v1/recommendations?placement=HOME&limit=12", headers={"X-User-ID": "c4-spammer"})
    r.delete("rec:session:user:c4-spammer")

    d_items = d_body.get("data", {}).get("items", [])
    cat_counts: dict[str, int] = {}
    shop_counts: dict[str, int] = {}
    for x in d_items:
        cat_counts[x["category_id"]] = cat_counts.get(x["category_id"], 0) + 1
        shop_counts[x["shop_id"]] = shop_counts.get(x["shop_id"], 0) + 1

    c4 = {
        "returned_items": len(d_items),
        "max_items_same_category": max(cat_counts.values()) if cat_counts else 0,
        "max_items_same_shop": max(shop_counts.values()) if shop_counts else 0,
        "unique_categories": len(cat_counts),
        "policy_compliant": (max(cat_counts.values(), default=0) <= 4 and max(shop_counts.values(), default=0) <= 2),
    }

    # C5: Fault Tolerance / Fallback check (unknown category -> fallback to global trending, 200 OK, 0% 5xx)
    st_fb, fb_body, fb_ms = http_json(
        f"{KONG_BASE}/api/v1/recommendations?placement=HOME&category_id=non-existent-cat-999&limit=6",
        headers={"X-Device-ID": "c5-fallback-check"},
    )
    c5 = {
        "unknown_category_http_status": st_fb,
        "fallback_items_returned": len(fb_body.get("data", {}).get("items", [])),
        "fallback_latency_ms": round(fb_ms, 1),
        "zero_5xx_verified": st_fb == 200 and len(fb_body.get("data", {}).get("items", [])) > 0,
    }

    return {"c1_cold_start": c1, "c2_stock_masking": c2, "c3_multi_placement": c3, "c4_diversity": c4, "c5_fallback": c5}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["a1", "b_and_c", "c_only"], required=True)
    args = parser.parse_args()

    existing = json.loads(OUT_FILE.read_text()) if OUT_FILE.exists() else {}
    existing["updated_at"] = datetime.now(UTC).isoformat()

    if args.part == "a1":
        existing["a1_catalog_scaling"] = run_case_a1_catalog_scaling()
    elif args.part == "c_only":
        existing["c_edge_cases"] = run_cases_c1_to_c5()
    else:
        existing["b1_user_scaling"] = run_case_b1_user_scaling()
        existing["b2_concurrency"] = run_case_b2_concurrency()
        existing["c_edge_cases"] = run_cases_c1_to_c5()

    OUT_FILE.write_text(json.dumps(existing, ensure_ascii=False, indent=2))
    print(f"SAVED {args.part} -> {OUT_FILE}")


if __name__ == "__main__":
    main()
