#!/usr/bin/env python3
from __future__ import annotations

import concurrent.futures
import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

KONG = "http://127.0.0.1:8888"
REPO = Path("/home/tankhangkm12/projects/ptithcm/TacaEcommerce-docker/services/recommendation-service")

ACCOUNTS = [
    {"email": "demo.kitchen@taca.vn", "password": "Password@123", "full_name": "Nguyễn Minh Bếp"},
    {"email": "demo.tech@taca.vn", "password": "Password@123", "full_name": "Trần Công Nghệ"},
    {"email": "demo.audio@taca.vn", "password": "Password@123", "full_name": "Lê Âm Thanh"},
]

def http_req(url, method="GET", payload=None, headers=None):
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8")
            ms = (time.perf_counter() - t0) * 1000.0
            return resp.status, json.loads(raw) if raw else {}, ms
    except urllib.error.HTTPError as e:
        ms = (time.perf_counter() - t0) * 1000.0
        return e.code, {}, ms

def get_tokens():
    toks = []
    for a in ACCOUNTS:
        st, b, _ = http_req(f"{KONG}/api/v1/auth/signin", "POST", {"identifier": a["email"], "password": a["password"], "remember_me": True})
        tok = b.get("data", {}).get("tokens", {}).get("access_token") or b.get("data", {}).get("access_token")
        if st == 200 and tok:
            toks.append(tok)
    return toks

def run_bench(tokens, n_requests, concurrency):
    def one_call(i):
        hdrs = {"X-Device-ID": f"perf-c{concurrency}-{i % 20}"}
        if tokens and i % 2 == 0:
            hdrs["Authorization"] = f"Bearer {tokens[i % len(tokens)]}"
        st, _, ms = http_req(f"{KONG}/api/v1/recommendations?placement=HOME&limit=6", headers=hdrs)
        return st, ms

    t0 = time.perf_counter()
    lats = []
    ok = 0
    if concurrency == 1:
        for i in range(n_requests):
            st, ms = one_call(i)
            if st == 200: ok += 1
            lats.append(ms)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            for st, ms in ex.map(one_call, range(n_requests)):
                if st == 200: ok += 1
                lats.append(ms)
    dur = time.perf_counter() - t0
    arr = np.array(lats, dtype=np.float64)
    return {
        "total_requests": n_requests,
        "concurrency": concurrency,
        "success_200_count": ok,
        "error_rate_pct": round(((n_requests - ok) / n_requests) * 100.0, 2),
        "total_duration_sec": round(dur, 2),
        "throughput_rps": round(n_requests / max(dur, 1e-6), 2),
        "latency_ms": {
            "min": round(float(np.min(arr)), 1),
            "avg": round(float(np.mean(arr)), 1),
            "p50": round(float(np.percentile(arr, 50)), 1),
            "p90": round(float(np.percentile(arr, 90)), 1),
            "p95": round(float(np.percentile(arr, 95)), 1),
            "p99": round(float(np.percentile(arr, 99)), 1),
            "max": round(float(np.max(arr)), 1),
        },
    }

def capture_docker_stats():
    out = subprocess.check_output(
        ["docker", "stats", "--no-stream", "--format", "{{.Name}}|{{.CPUPerc}}|{{.MemUsage}}|{{.MemPerc}}|{{.NetIO}}|{{.PIDs}}"],
        text=True,
    )
    wanted = {
        "taca-recommendation", "taca-redis", "taca-elasticsearch", "taca-mysql",
        "taca-minio", "taca-kong-gateway", "taca-user-auth", "taca-product-catalog"
    }
    rows = []
    for line in out.strip().splitlines():
        p = line.split("|")
        if len(p) == 6 and p[0] in wanted:
            rows.append({"container": p[0], "cpu_pct": p[1], "mem_usage": p[2], "mem_pct": p[3], "net_io": p[4], "pids": p[5]})
    return rows

def main():
    tokens = get_tokens()
    # Warmup
    for i in range(5):
        http_req(f"{KONG}/api/v1/recommendations?placement=HOME&limit=6", headers={"X-Device-ID": f"warm-{i}"})
    c1 = run_bench(tokens, n_requests=100, concurrency=1)
    c10 = run_bench(tokens, n_requests=200, concurrency=10)
    stats = capture_docker_stats()
    report = {
        "generated_at": int(time.time()),
        "verified_jwt_accounts": len(tokens),
        "single_user_c1": c1,
        "concurrent_c10": c10,
        "docker_resources": stats,
        "model_artifact_kb": round(268362 / 1024, 1),
        "model_version": "lgbm_colab_v1 (ONNX INT8)",
    }
    out = REPO / "artifacts" / "qa-proof" / "perf_resources_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("JWT_ACCOUNTS:", len(tokens))
    print("C1_INTERACTIVE:", json.dumps(c1["latency_ms"]), "RPS:", c1["throughput_rps"])
    print("C10_CONCURRENT:", json.dumps(c10["latency_ms"]), "RPS:", c10["throughput_rps"])

if __name__ == "__main__":
    main()
