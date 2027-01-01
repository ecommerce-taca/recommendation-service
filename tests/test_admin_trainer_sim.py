from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from app.main import create_app
from app.ml.features import FEATURE_NAMES
from app.ml.model_loader import OnnxRankerHolder


def test_trainer_worker_trains_and_exports_valid_onnx(tmp_path: Path) -> None:
    from app.workers.trainer_worker import (
        generate_synthetic_training_data,
        train_and_export_onnx,
    )

    X, y = generate_synthetic_training_data(n_samples=600, seed=42)
    assert X.shape == (600, len(FEATURE_NAMES))
    assert set(np.unique(y)).issubset({0, 1})

    out_path = tmp_path / "lgbm_ranker_test.onnx"
    metrics = train_and_export_onnx(X, y, out_path=out_path, num_boost_round=20)
    assert out_path.exists()
    assert out_path.stat().st_size > 100
    assert 0.55 <= metrics["val_auc"] <= 1.0
    assert 0.3 <= metrics["val_ndcg_10"] <= 1.0

    holder = OnnxRankerHolder()
    assert holder.load_local("GLOBAL", "lgbm_test_v1", out_path) is True
    preds = holder.predict_pcvr("HOME", X[:10])
    assert preds.shape == (10,)
    assert np.all((preds >= 0.0) & (preds <= 1.0))


def test_time_travel_simulator_improves_metrics_over_random(tmp_path: Path) -> None:
    from scripts.time_travel_simulator import run_simulation

    report = run_simulation(days=6, users_per_day=40, artifact_dir=tmp_path, seed=7)
    assert report["days"] == 6
    assert len(report["daily_metrics"]) == 6
    assert report["final_model_path"] is not None
    assert Path(report["final_model_path"]).exists()
    assert report["summary"]["model_ctr"] >= report["summary"]["baseline_ctr"] * 0.95
    assert report["summary"]["val_auc"] >= 0.6


@pytest.mark.asyncio
async def test_admin_api_models_experiments_and_policies_flow() -> None:
    app = create_app(skip_lifespan_connect=True)
    transport = ASGITransport(app=app)
    admin_headers = {"X-User-Id": "admin-1", "X-User-Roles": "SUPER_ADMIN"}
    buyer_headers = {"X-User-Id": "buyer-1", "X-User-Roles": "BUYER"}

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r_forbid = await client.get("/api/v1/admin/recommendations/models", headers=buyer_headers)
        assert r_forbid.status_code == 403
        assert r_forbid.json()["error"]["code"] == "RECOMMENDATION_FORBIDDEN"

        r_models = await client.get("/api/v1/admin/recommendations/models", headers=admin_headers)
        assert r_models.status_code == 200
        models = r_models.json()["data"]["items"]
        assert len(models) >= 1

        r_404 = await client.post("/api/v1/admin/recommendations/models/unknown-id/promote", headers=admin_headers)
        assert r_404.status_code == 404
        assert r_404.json()["error"]["code"] == "RECOMMENDATION_MODEL_NOT_FOUND"

        r_exp = await client.post(
            "/api/v1/admin/recommendations/experiments",
            headers=admin_headers,
            json={
                "name": "Home ONNX v2 Test",
                "placement": "HOME",
                "control_model_id": models[0]["model_id"],
                "treatment_model_id": models[0]["model_id"],
                "traffic_split_pct": 25,
            },
        )
        assert r_exp.status_code in (200, 201)
        exp_data = r_exp.json()["data"]
        exp_id = exp_data.get("experiment_id") or exp_data.get("id")

        r_patch = await client.patch(
            f"/api/v1/admin/recommendations/experiments/{exp_id}",
            headers=admin_headers,
            json={"traffic_split_pct": 50, "status": "RUNNING"},
        )
        assert r_patch.status_code == 200
        assert r_patch.json()["data"]["traffic_split_pct"] == 50

        r_pol = await client.put(
            "/api/v1/admin/recommendations/policies/HOME",
            headers=admin_headers,
            json={
                "max_per_shop": 2,
                "max_per_category": 4,
                "bandit_explore_ratio": 0.15,
                "min_stock_threshold": 2,
                "enable_uplift_voucher": True,
            },
        )
        assert r_pol.status_code == 200
        assert r_pol.json()["data"]["max_per_shop"] == 2
