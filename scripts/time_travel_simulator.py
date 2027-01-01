from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from app.ml.features import FEATURE_NAMES
from app.ml.model_loader import OnnxRankerHolder
from app.workers.trainer_worker import (
    generate_synthetic_training_data,
    train_and_export_onnx,
)


def run_simulation(
    *,
    days: int = 30,
    users_per_day: int = 120,
    candidates_per_user: int = 15,
    top_k: int = 5,
    artifact_dir: str | Path = "artifacts/simulator",
    seed: int = 42,
) -> dict[str, Any]:
    """30-day Time-Travel Self-Learning Simulator (Baseline vs. LightGBM ONNX)."""
    rng = np.random.default_rng(seed)
    art_dir = Path(artifact_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    holder = OnnxRankerHolder()
    collected_X: list[np.ndarray] = []
    collected_y: list[np.ndarray] = []
    daily_metrics: list[dict[str, Any]] = []
    final_model_path: str | None = None
    last_val_auc = 0.5
    last_val_ndcg = 0.0

    for day in range(1, days + 1):
        day_X, day_y = generate_synthetic_training_data(
            n_samples=users_per_day * candidates_per_user,
            seed=seed + day * 101,
        )
        day_X_3d = day_X.reshape(users_per_day, candidates_per_user, len(FEATURE_NAMES))
        day_y_2d = day_y.reshape(users_per_day, candidates_per_user)

        baseline_hits = 0
        model_hits = 0
        total_impressions = users_per_day * top_k

        for u in range(users_per_day):
            cand_X = day_X_3d[u]
            cand_y = day_y_2d[u]

            # Random baseline top-K
            rand_idx = rng.choice(candidates_per_user, size=top_k, replace=False)
            baseline_hits += int(cand_y[rand_idx].sum())

            # Model (heuristic before first retrain, then ONNX LightGBM)
            scores = holder.predict_pcvr("HOME", cand_X)
            top_idx = np.argsort(-scores)[:top_k]
            model_hits += int(cand_y[top_idx].sum())

            # Collect logged impressions + negative samples (unbiased exploration) for retrain
            collected_X.append(cand_X)
            collected_y.append(cand_y)

        baseline_ctr = baseline_hits / total_impressions
        model_ctr = model_hits / total_impressions

        retrained = False
        if day in (3, 7, 14, 21, days) or (days < 10 and day in (2, days)):
            X_all = np.vstack(collected_X)
            y_all = np.concatenate(collected_y)
            if len(np.unique(y_all)) > 1 and len(X_all) >= 100:
                model_file = art_dir / f"lgbm_day_{day}.onnx"
                metrics = train_and_export_onnx(X_all, y_all, out_path=model_file, num_boost_round=40, seed=seed + day)
                holder.load_local("GLOBAL", f"lgbm_day_{day}", model_file)
                final_model_path = str(model_file)
                last_val_auc = metrics["val_auc"]
                last_val_ndcg = metrics["val_ndcg_10"]
                retrained = True

        daily_metrics.append({
            "day": day,
            "baseline_ctr": round(baseline_ctr, 4),
            "model_ctr": round(model_ctr, 4),
            "lift_pct": round(((model_ctr - baseline_ctr) / max(baseline_ctr, 1e-6)) * 100.0, 2),
            "active_model": holder.active_version("HOME"),
            "retrained": retrained,
        })

    avg_base = float(np.mean([d["baseline_ctr"] for d in daily_metrics]))
    avg_model = float(np.mean([d["model_ctr"] for d in daily_metrics]))
    summary = {
        "baseline_ctr": round(avg_base, 4),
        "model_ctr": round(avg_model, 4),
        "ctr_lift_pct": round(((avg_model - avg_base) / max(avg_base, 1e-6)) * 100.0, 2),
        "val_auc": round(last_val_auc, 4),
        "val_ndcg_10": round(last_val_ndcg, 4),
        "final_active_model": holder.active_version("HOME"),
    }
    report = {
        "days": days,
        "users_per_day": users_per_day,
        "final_model_path": final_model_path,
        "summary": summary,
        "daily_metrics": daily_metrics,
    }
    (art_dir / "simulation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--users-per-day", type=int, default=120)
    parser.add_argument("--artifact-dir", type=str, default="artifacts/simulator")
    args = parser.parse_args()
    rep = run_simulation(days=args.days, users_per_day=args.users_per_day, artifact_dir=args.artifact_dir)
    print(json.dumps(rep["summary"], indent=2))
