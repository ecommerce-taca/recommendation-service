#!/usr/bin/env python3
import json
import time
import uuid
import urllib.request
import urllib.parse
from pathlib import Path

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

def http_json(url, method="GET", payload=None, headers=None):
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=15) as resp:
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
    by_cat = {}
    all_items = {}
    for h in hits:
        src = h["_source"]
        sku = src["sku_id"]
        cat = src.get("category_id", "unknown")
        all_items[sku] = src
        by_cat.setdefault(cat, []).append(src)
    return all_items, by_cat

def send_telemetry(device_id, user_id, item, event_type):
    payload = {
        "events": [
            {
                "event_id": f"ev-{uuid.uuid4().hex[:12]}",
                "event_type": event_type,
                "sku_id": item["sku_id"],
                "product_id": item["sku_id"],
                "category_id": item.get("category_id", ""),
                "placement": "HOME",
            }
        ]
    }
    headers = {"X-Device-ID": device_id}
    if user_id:
        headers["X-User-ID"] = user_id
    return http_json(f"{KONG_BASE}/api/v1/telemetry/events", method="POST", payload=payload, headers=headers)

def get_recs(device_id, user_id=None, limit=6):
    qs = {"placement": "HOME", "limit": str(limit)}
    url = f"{KONG_BASE}/api/v1/recommendations?{urllib.parse.urlencode(qs)}"
    headers = {"X-Device-ID": device_id}
    if user_id:
        headers["X-User-ID"] = user_id
    return http_json(url, method="GET", headers=headers)

def main():
    all_items, by_cat = fetch_es_catalog()
    total_products = len(all_items)
    total_cats = len(by_cat)
    ts = int(time.time())

    # 1. Cold-Start Guest
    guest_dev = f"bench-guest-{ts}"
    _, guest_raw, guest_ms = get_recs(guest_dev, user_id=None, limit=6)
    guest_data = guest_raw.get("data", guest_raw)
    guest_meta = guest_raw.get("meta", {})
    guest_items = guest_data.get("items", [])
    guest_record = {
        "persona": "Guest (Cold-Start)",
        "user_id": None,
        "device_id": guest_dev,
        "target_category_id": None,
        "target_category_name": "Không có (Khách vãng lai)",
        "seed_interactions": [],
        "latency_ms": guest_ms,
        "model_version": guest_meta.get("model_version") or guest_data.get("model_version"),
        "personalized": False,
        "precision_at_6": None,
        "recommended_items": [
            {
                "sku_id": it["sku_id"],
                "title": it.get("title"),
                "category_id": all_items.get(it["sku_id"], {}).get("category_id"),
                "category_name": CATEGORY_NAMES.get(all_items.get(it["sku_id"], {}).get("category_id"), "Khác"),
                "price": it.get("price"),
                "reason_code": it.get("reason_code"),
                "score": it.get("score"),
                "image_url": it.get("image_url") or all_items.get(it["sku_id"], {}).get("image_url"),
            }
            for it in guest_items
        ],
    }

    # 2. 10 Distinct Users (one per category)
    ordered_cats = list(CATEGORY_NAMES.keys())
    user_records = []
    for idx, cat_id in enumerate(ordered_cats, start=1):
        cat_name = CATEGORY_NAMES[cat_id]
        cat_items = by_cat.get(cat_id, [])
        assert len(cat_items) >= 2, f"Category {cat_id} has fewer than 2 items!"
        seeds = cat_items[:2]
        uid = f"user_{idx:02d}_{ts}"
        dev = f"dev_u{idx:02d}_{ts}"

        for s in seeds:
            send_telemetry(dev, uid, s, "VIEW_PDP")
            send_telemetry(dev, uid, s, "CLICK")

        time.sleep(0.05)
        _, raw, ms = get_recs(dev, user_id=uid, limit=6)
        data = raw.get("data", raw)
        meta = raw.get("meta", {})
        recs = data.get("items", [])
        hits_in_cat = sum(
            1 for it in recs if all_items.get(it["sku_id"], {}).get("category_id") == cat_id
        )
        p_at_6 = round(hits_in_cat / max(len(recs), 1), 4)

        user_records.append({
            "user_index": idx,
            "persona": f"User {idx:02d} — {cat_name}",
            "user_id": uid,
            "device_id": dev,
            "target_category_id": cat_id,
            "target_category_name": cat_name,
            "seed_interactions": [{"sku_id": s["sku_id"], "title": s["title"]} for s in seeds],
            "latency_ms": ms,
            "model_version": meta.get("model_version") or data.get("model_version"),
            "personalized": any(it.get("reason_code") != "TRENDING" for it in recs),
            "hits_in_target_category": hits_in_cat,
            "precision_at_6": p_at_6,
            "recommended_items": [
                {
                    "sku_id": it["sku_id"],
                    "title": it.get("title"),
                    "category_id": all_items.get(it["sku_id"], {}).get("category_id"),
                    "category_name": CATEGORY_NAMES.get(all_items.get(it["sku_id"], {}).get("category_id"), "Khác"),
                    "price": it.get("price"),
                    "reason_code": it.get("reason_code"),
                    "score": it.get("score"),
                    "image_url": it.get("image_url") or all_items.get(it["sku_id"], {}).get("image_url"),
                }
                for it in recs
            ],
        })

    # Pairwise Jaccard overlap across 10 users
    sku_sets = [set(it["sku_id"] for it in u["recommended_items"]) for u in user_records]
    overlaps = []
    for i in range(len(sku_sets)):
        for j in range(i + 1, len(sku_sets)):
            union = sku_sets[i] | sku_sets[j]
            inter = sku_sets[i] & sku_sets[j]
            overlaps.append(len(inter) / len(union) if union else 0.0)

    all_unique_skus = set().union(*sku_sets) if sku_sets else set()
    mean_precision = round(sum(u["precision_at_6"] for u in user_records) / len(user_records), 4)
    mean_jaccard = round(sum(overlaps) / len(overlaps), 4) if overlaps else 0.0
    mean_latency = round(sum(u["latency_ms"] for u in user_records) / len(user_records), 1)

    report = {
        "timestamp": ts,
        "catalog_summary": {
            "total_products": total_products,
            "total_categories": total_cats,
            "per_category_counts": {CATEGORY_NAMES.get(k, k): len(v) for k, v in by_cat.items()},
        },
        "benchmark_metrics": {
            "num_users_tested": len(user_records),
            "includes_cold_start_guest": True,
            "mean_category_precision_at_6": mean_precision,
            "mean_pairwise_jaccard_overlap": mean_jaccard,
            "unique_skus_recommended_across_10_users": len(all_unique_skus),
            "max_possible_skus": len(user_records) * 6,
            "mean_latency_ms": mean_latency,
        },
        "guest_cold_start": guest_record,
        "users": user_records,
    }

    out_path = Path("/home/tankhangkm12/projects/ptithcm/TacaEcommerce-docker/services/recommendation-service/artifacts/qa-proof/ten_users_benchmark.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"CATALOG: {total_products} products across {total_cats} categories")
    print(f"10-USER BENCHMARK: Mean Precision@6 = {mean_precision*100:.1f}% | Mean Pairwise Overlap = {mean_jaccard*100:.2f}% | Unique SKUs = {len(all_unique_skus)}/60 | Avg Latency = {mean_latency}ms")
    print(f"  [GUEST] Cold-Start | {guest_ms:5.1f}ms | Top3: " + ", ".join((it['title'] or '')[:28] for it in guest_record['recommended_items'][:3]))
    for u in user_records:
        top3 = ", ".join((it["title"] or "")[:28] for it in u["recommended_items"][:3])
        reasons = set(it["reason_code"] for it in u["recommended_items"])
        print(f"  [{u['user_index']:02d}] {u['target_category_name']:<24} | P@6={u['hits_in_target_category']}/6 ({u['precision_at_6']*100:5.1f}%) | {u['latency_ms']:5.1f}ms | {reasons} | Top3: {top3}")

if __name__ == "__main__":
    main()
