from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

DEFAULT_POLICIES: dict[str, dict[str, Any]] = {
    "HOME": {"placement": "HOME", "max_per_shop": 2, "max_per_category": 4, "bandit_explore_ratio": 0.15, "min_stock_threshold": 1, "enable_uplift_voucher": True, "updated_by": "system"},
    "PDP": {"placement": "PDP", "max_per_shop": 2, "max_per_category": 4, "bandit_explore_ratio": 0.10, "min_stock_threshold": 1, "enable_uplift_voucher": True, "updated_by": "system"},
    "CART": {"placement": "CART", "max_per_shop": 2, "max_per_category": 4, "bandit_explore_ratio": 0.05, "min_stock_threshold": 1, "enable_uplift_voucher": True, "updated_by": "system"},
}


class InMemoryControlPlaneRepo:
    def __init__(self) -> None:
        self.models: dict[str, dict[str, Any]] = {
            "model-baseline-v1": {
                "model_id": "model-baseline-v1",
                "model_name": "taca_lgbm_ranker",
                "version": "heuristic_baseline_v1",
                "placement": "HOME",
                "framework": "LIGHTGBM_ONNX",
                "artifact_uri": "local://artifacts/lgbm_ranker_int8.onnx",
                "metrics_json": {"val_auc": 0.72, "val_ndcg_10": 0.68},
                "status": "ACTIVE",
                "created_at": datetime.now(UTC).isoformat(),
            }
        }
        self.experiments: dict[str, dict[str, Any]] = {}
        self.policies: dict[str, dict[str, Any]] = {k: dict(v) for k, v in DEFAULT_POLICIES.items()}
        self.sku_bits: dict[str, int] = {}

    async def ping(self) -> bool:
        return True

    async def allocate_sku_bit(self, sku_id: str) -> int:
        if sku_id not in self.sku_bits:
            self.sku_bits[sku_id] = len(self.sku_bits) + 1
        return self.sku_bits[sku_id]

    async def list_policies(self) -> list[dict[str, Any]]:
        return list(self.policies.values())

    async def get_policy(self, placement: str) -> dict[str, Any]:
        return dict(self.policies.get(placement.upper(), DEFAULT_POLICIES["HOME"]))

    async def upsert_policy(self, placement: str, data: dict[str, Any], updated_by: str) -> dict[str, Any]:
        key = placement.upper()
        row = {
            "placement": key,
            "max_per_shop": int(data["max_per_shop"]),
            "max_per_category": int(data["max_per_category"]),
            "bandit_explore_ratio": float(data["bandit_explore_ratio"]),
            "min_stock_threshold": int(data["min_stock_threshold"]),
            "enable_uplift_voucher": bool(data["enable_uplift_voucher"]),
            "updated_by": updated_by,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        self.policies[key] = row
        return row

    async def register_model(self, model: dict[str, Any]) -> dict[str, Any]:
        mid = model.get("model_id") or str(uuid.uuid4())
        row = {
            "model_id": mid,
            "model_name": model["model_name"],
            "version": model["version"],
            "placement": model["placement"].upper(),
            "framework": model.get("framework", "LIGHTGBM_ONNX"),
            "artifact_uri": model["artifact_uri"],
            "metrics_json": model.get("metrics_json") or {},
            "status": model.get("status", "STAGING"),
            "created_at": datetime.now(UTC).isoformat(),
        }
        self.models[mid] = row
        return row

    async def list_models(self) -> list[dict[str, Any]]:
        return sorted(self.models.values(), key=lambda x: x["created_at"], reverse=True)

    async def get_model(self, model_id: str) -> dict[str, Any] | None:
        return self.models.get(model_id)

    async def promote_model(self, model_id: str) -> dict[str, Any] | None:
        target = self.models.get(model_id)
        if not target:
            return None
        for m in self.models.values():
            if m["placement"] == target["placement"] and m["status"] == "ACTIVE":
                m["status"] = "ARCHIVED"
        target["status"] = "ACTIVE"
        return target

    async def rollback_model(self, model_id: str) -> dict[str, Any] | None:
        return await self.promote_model(model_id)

    async def list_experiments(self) -> list[dict[str, Any]]:
        return list(self.experiments.values())

    async def get_running_experiment(self, placement: str) -> dict[str, Any] | None:
        for e in self.experiments.values():
            if e["placement"] == placement.upper() and e["status"] == "RUNNING":
                return e
        return None

    async def create_experiment(self, data: dict[str, Any]) -> dict[str, Any]:
        eid = str(uuid.uuid4())
        row = {
            "experiment_id": eid,
            "name": data["name"],
            "placement": data["placement"].upper(),
            "control_model_id": data["control_model_id"],
            "treatment_model_id": data["treatment_model_id"],
            "traffic_split_pct": int(data.get("traffic_split_pct", 10)),
            "status": data.get("status", "RUNNING"),
            "start_at": datetime.now(UTC).isoformat(),
            "end_at": None,
            "metrics": {
                "A": {"impressions": 0, "clicks": 0, "add_to_carts": 0, "orders": 0, "gmv_vnd": 0},
                "B": {"impressions": 0, "clicks": 0, "add_to_carts": 0, "orders": 0, "gmv_vnd": 0},
            },
        }
        self.experiments[eid] = row
        return row

    async def update_experiment(self, experiment_id: str, data: dict[str, Any]) -> dict[str, Any] | None:
        exp = self.experiments.get(experiment_id)
        if not exp:
            return None
        if "traffic_split_pct" in data and data["traffic_split_pct"] is not None:
            exp["traffic_split_pct"] = int(data["traffic_split_pct"])
        if "status" in data and data["status"] is not None:
            exp["status"] = str(data["status"]).upper()
            if exp["status"] in ("STOPPED", "PROMOTED", "ROLLED_BACK"):
                exp["end_at"] = datetime.now(UTC).isoformat()
        return exp


class MySQLControlPlaneRepo:
    def __init__(self, dsn: str) -> None:
        self.engine: AsyncEngine = create_async_engine(dsn, pool_pre_ping=True, pool_size=5, max_overflow=10)

    async def close(self) -> None:
        await self.engine.dispose()

    async def ping(self) -> bool:
        try:
            async with self.engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    async def allocate_sku_bit(self, sku_id: str) -> int:
        async with self.engine.begin() as conn:
            res = await conn.execute(text("SELECT bit_offset FROM sku_bit_mapping WHERE sku_id = :s"), {"s": sku_id})
            row = res.first()
            if row:
                return int(row[0])
            await conn.execute(text("INSERT IGNORE INTO sku_bit_mapping (sku_id) VALUES (:s)"), {"s": sku_id})
            res2 = await conn.execute(text("SELECT bit_offset FROM sku_bit_mapping WHERE sku_id = :s"), {"s": sku_id})
            return int(res2.scalar_one())

    async def list_policies(self) -> list[dict[str, Any]]:
        async with self.engine.connect() as conn:
            res = await conn.execute(text("SELECT placement, max_per_shop, max_per_category, bandit_explore_ratio, min_stock_threshold, enable_uplift_voucher, updated_by, updated_at FROM decision_policies"))
            rows = []
            for r in res.mappings():
                rows.append({
                    "placement": r["placement"],
                    "max_per_shop": int(r["max_per_shop"]),
                    "max_per_category": int(r["max_per_category"]),
                    "bandit_explore_ratio": float(r["bandit_explore_ratio"]),
                    "min_stock_threshold": int(r["min_stock_threshold"]),
                    "enable_uplift_voucher": bool(r["enable_uplift_voucher"]),
                    "updated_by": r["updated_by"],
                    "updated_at": r["updated_at"].isoformat() if r["updated_at"] else None,
                })
            return rows or list(DEFAULT_POLICIES.values())

    async def get_policy(self, placement: str) -> dict[str, Any]:
        async with self.engine.connect() as conn:
            res = await conn.execute(
                text("SELECT placement, max_per_shop, max_per_category, bandit_explore_ratio, min_stock_threshold, enable_uplift_voucher, updated_by FROM decision_policies WHERE placement = :p"),
                {"p": placement.upper()},
            )
            r = res.mappings().first()
            if not r:
                return dict(DEFAULT_POLICIES.get(placement.upper(), DEFAULT_POLICIES["HOME"]))
            return {
                "placement": r["placement"],
                "max_per_shop": int(r["max_per_shop"]),
                "max_per_category": int(r["max_per_category"]),
                "bandit_explore_ratio": float(r["bandit_explore_ratio"]),
                "min_stock_threshold": int(r["min_stock_threshold"]),
                "enable_uplift_voucher": bool(r["enable_uplift_voucher"]),
                "updated_by": r["updated_by"],
            }

    async def upsert_policy(self, placement: str, data: dict[str, Any], updated_by: str) -> dict[str, Any]:
        key = placement.upper()
        async with self.engine.begin() as conn:
            await conn.execute(
                text("""
                    INSERT INTO decision_policies (placement, max_per_shop, max_per_category, bandit_explore_ratio, min_stock_threshold, enable_uplift_voucher, updated_by)
                    VALUES (:p, :ms, :mc, :br, :st, :uv, :ub)
                    ON DUPLICATE KEY UPDATE
                      max_per_shop=:ms, max_per_category=:mc, bandit_explore_ratio=:br,
                      min_stock_threshold=:st, enable_uplift_voucher=:uv, updated_by=:ub, updated_at=CURRENT_TIMESTAMP(3)
                """),
                {
                    "p": key,
                    "ms": int(data["max_per_shop"]),
                    "mc": int(data["max_per_category"]),
                    "br": float(data["bandit_explore_ratio"]),
                    "st": int(data["min_stock_threshold"]),
                    "uv": 1 if data["enable_uplift_voucher"] else 0,
                    "ub": updated_by,
                },
            )
        return await self.get_policy(key)

    async def register_model(self, model: dict[str, Any]) -> dict[str, Any]:
        mid = model.get("model_id") or str(uuid.uuid4())
        async with self.engine.begin() as conn:
            await conn.execute(
                text("""
                    INSERT INTO model_registry (model_id, model_name, version, placement, framework, artifact_uri, metrics_json, status)
                    VALUES (:id, :name, :ver, :pl, :fw, :uri, :mj, :st)
                    ON DUPLICATE KEY UPDATE artifact_uri=:uri, metrics_json=:mj, status=:st
                """),
                {
                    "id": mid,
                    "name": model["model_name"],
                    "ver": model["version"],
                    "pl": model["placement"].upper(),
                    "fw": model.get("framework", "LIGHTGBM_ONNX"),
                    "uri": model["artifact_uri"],
                    "mj": json.dumps(model.get("metrics_json") or {}),
                    "st": model.get("status", "STAGING"),
                },
            )
        return await self.get_model(mid) or {"model_id": mid, **model}

    async def list_models(self) -> list[dict[str, Any]]:
        async with self.engine.connect() as conn:
            res = await conn.execute(text("SELECT model_id, model_name, version, placement, framework, artifact_uri, metrics_json, status, created_at FROM model_registry ORDER BY created_at DESC"))
            out = []
            for r in res.mappings():
                mj = json.loads(r["metrics_json"]) if isinstance(r["metrics_json"], str) else (r["metrics_json"] or {})
                out.append({
                    "model_id": r["model_id"],
                    "model_name": r["model_name"],
                    "version": r["version"],
                    "placement": r["placement"],
                    "framework": r["framework"],
                    "artifact_uri": r["artifact_uri"],
                    "metrics_json": mj,
                    "status": r["status"],
                    "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                })
            return out

    async def get_model(self, model_id: str) -> dict[str, Any] | None:
        async with self.engine.connect() as conn:
            res = await conn.execute(text("SELECT model_id, model_name, version, placement, framework, artifact_uri, metrics_json, status, created_at FROM model_registry WHERE model_id = :id"), {"id": model_id})
            r = res.mappings().first()
            if not r:
                return None
            mj = json.loads(r["metrics_json"]) if isinstance(r["metrics_json"], str) else (r["metrics_json"] or {})
            return {
                "model_id": r["model_id"],
                "model_name": r["model_name"],
                "version": r["version"],
                "placement": r["placement"],
                "framework": r["framework"],
                "artifact_uri": r["artifact_uri"],
                "metrics_json": mj,
                "status": r["status"],
                "created_at": r["created_at"].isoformat() if r["created_at"] else None,
            }

    async def promote_model(self, model_id: str) -> dict[str, Any] | None:
        target = await self.get_model(model_id)
        if not target:
            return None
        async with self.engine.begin() as conn:
            await conn.execute(text("UPDATE model_registry SET status='ARCHIVED' WHERE placement=:pl AND status='ACTIVE'"), {"pl": target["placement"]})
            await conn.execute(text("UPDATE model_registry SET status='ACTIVE' WHERE model_id=:id"), {"id": model_id})
        return await self.get_model(model_id)

    async def rollback_model(self, model_id: str) -> dict[str, Any] | None:
        return await self.promote_model(model_id)

    async def list_experiments(self) -> list[dict[str, Any]]:
        async with self.engine.connect() as conn:
            res = await conn.execute(text("SELECT experiment_id, name, placement, control_model_id, treatment_model_id, traffic_split_pct, status, start_at, end_at FROM experiments ORDER BY created_at DESC"))
            exps = []
            for r in res.mappings():
                eid = r["experiment_id"]
                mres = await conn.execute(
                    text("SELECT variant, SUM(impressions) AS imp, SUM(clicks) AS clk, SUM(add_to_carts) AS atc, SUM(orders) AS ord, SUM(gmv_vnd) AS gmv FROM experiment_metrics_daily WHERE experiment_id = :eid GROUP BY variant"),
                    {"eid": eid},
                )
                metrics = {"A": {"impressions": 0, "clicks": 0, "add_to_carts": 0, "orders": 0, "gmv_vnd": 0}, "B": {"impressions": 0, "clicks": 0, "add_to_carts": 0, "orders": 0, "gmv_vnd": 0}}
                for mr in mres.mappings():
                    metrics[mr["variant"]] = {
                        "impressions": int(mr["imp"] or 0),
                        "clicks": int(mr["clk"] or 0),
                        "add_to_carts": int(mr["atc"] or 0),
                        "orders": int(mr["ord"] or 0),
                        "gmv_vnd": int(mr["gmv"] or 0),
                    }
                exps.append({
                    "experiment_id": eid,
                    "name": r["name"],
                    "placement": r["placement"],
                    "control_model_id": r["control_model_id"],
                    "treatment_model_id": r["treatment_model_id"],
                    "traffic_split_pct": int(r["traffic_split_pct"]),
                    "status": r["status"],
                    "start_at": r["start_at"].isoformat() if r["start_at"] else None,
                    "end_at": r["end_at"].isoformat() if r["end_at"] else None,
                    "metrics": metrics,
                })
            return exps

    async def get_running_experiment(self, placement: str) -> dict[str, Any] | None:
        async with self.engine.connect() as conn:
            res = await conn.execute(
                text("SELECT experiment_id, name, placement, control_model_id, treatment_model_id, traffic_split_pct, status FROM experiments WHERE placement=:pl AND status='RUNNING' LIMIT 1"),
                {"pl": placement.upper()},
            )
            r = res.mappings().first()
            return dict(r) if r else None

    async def create_experiment(self, data: dict[str, Any]) -> dict[str, Any]:
        eid = str(uuid.uuid4())
        async with self.engine.begin() as conn:
            await conn.execute(
                text("""
                    INSERT INTO experiments (experiment_id, name, placement, control_model_id, treatment_model_id, traffic_split_pct, status, start_at)
                    VALUES (:id, :name, :pl, :cm, :tm, :pct, :st, CURRENT_TIMESTAMP(3))
                """),
                {
                    "id": eid,
                    "name": data["name"],
                    "pl": data["placement"].upper(),
                    "cm": data["control_model_id"],
                    "tm": data["treatment_model_id"],
                    "pct": int(data.get("traffic_split_pct", 10)),
                    "st": data.get("status", "RUNNING"),
                },
            )
        all_exps = await self.list_experiments()
        return next(e for e in all_exps if e["experiment_id"] == eid)

    async def update_experiment(self, experiment_id: str, data: dict[str, Any]) -> dict[str, Any] | None:
        async with self.engine.begin() as conn:
            if "traffic_split_pct" in data and data["traffic_split_pct"] is not None:
                await conn.execute(text("UPDATE experiments SET traffic_split_pct=:pct WHERE experiment_id=:id"), {"pct": int(data["traffic_split_pct"]), "id": experiment_id})
            if "status" in data and data["status"] is not None:
                st = str(data["status"]).upper()
                if st in ("STOPPED", "PROMOTED", "ROLLED_BACK"):
                    await conn.execute(text("UPDATE experiments SET status=:st, end_at=CURRENT_TIMESTAMP(3) WHERE experiment_id=:id"), {"st": st, "id": experiment_id})
                else:
                    await conn.execute(text("UPDATE experiments SET status=:st WHERE experiment_id=:id"), {"st": st, "id": experiment_id})
        all_exps = await self.list_experiments()
        return next((e for e in all_exps if e["experiment_id"] == experiment_id), None)
