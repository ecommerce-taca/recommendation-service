from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from onnxmltools.convert import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType
from sklearn.metrics import roc_auc_score

from app.ml.features import FEATURE_NAMES


def compute_ndcg_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 10) -> float:
    if len(y_true) == 0:
        return 0.0
    order = np.argsort(-y_score)[:k]
    gains = y_true[order]
    discounts = np.log2(np.arange(2, len(gains) + 2))
    dcg = float(np.sum(gains / discounts))
    ideal_order = np.argsort(-y_true)[:k]
    ideal_gains = y_true[ideal_order]
    idcg = float(np.sum(ideal_gains / np.log2(np.arange(2, len(ideal_gains) + 2))))
    return dcg / idcg if idcg > 0 else 0.0


def generate_synthetic_training_data(
    n_samples: int = 4000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic 16-feature Taca e-commerce interaction dataset."""
    rng = np.random.default_rng(seed)
    u_aov = rng.lognormal(mean=12.7, sigma=0.5, size=n_samples)
    u_sens = rng.uniform(0.1, 0.9, size=n_samples)
    u_orders = rng.poisson(lam=4.0, size=n_samples).astype(np.float32)
    u_top_cat = rng.beta(1.5, 3.0, size=n_samples)

    i_price = rng.lognormal(mean=12.6, sigma=0.6, size=n_samples)
    i_disc = rng.choice([0, 5, 10, 15, 20, 30, 40], size=n_samples, p=[0.3, 0.15, 0.2, 0.15, 0.1, 0.06, 0.04])
    i_rating = np.clip(rng.normal(4.5, 0.4, size=n_samples), 2.0, 5.0)
    i_cvr = np.clip(rng.beta(2.0, 45.0, size=n_samples), 0.002, 0.25)

    cosine = np.clip(rng.beta(2.5, 2.5, size=n_samples), 0.0, 1.0)
    price_ratio = i_price / np.maximum(u_aov, 1.0)
    same_cat = rng.binomial(1, 0.35, size=n_samples).astype(np.float32)
    cooccur = rng.exponential(scale=1.5, size=n_samples)
    shop_aff = rng.beta(1.2, 4.0, size=n_samples)
    placement_id = rng.choice([0, 1, 2], size=n_samples, p=[0.5, 0.35, 0.15]).astype(np.float32)
    hour_bucket = rng.integers(0, 6, size=n_samples).astype(np.float32)
    is_weekend = rng.binomial(1, 2 / 7, size=n_samples).astype(np.float32)

    X = np.column_stack([
        u_aov, u_sens, u_orders, u_top_cat,
        i_price, i_disc, i_rating, i_cvr,
        cosine, price_ratio, same_cat, cooccur,
        shop_aff, placement_id, hour_bucket, is_weekend,
    ]).astype(np.float32)

    logit = (
        -3.2
        + 2.4 * cosine
        + 1.2 * u_top_cat
        + 0.7 * same_cat
        + 0.9 * (i_rating - 4.0)
        + 0.025 * i_disc
        + 8.0 * i_cvr
        + 0.35 * np.log1p(cooccur)
        + 0.8 * shop_aff
        - 0.65 * np.abs(np.log(np.clip(price_ratio, 0.1, 10.0)))
        + 0.2 * is_weekend
        + rng.normal(0.0, 0.35, size=n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -10.0, 10.0)))
    y = rng.binomial(1, prob).astype(np.int32)
    return X, y


def train_and_export_onnx(
    X: np.ndarray,
    y: np.ndarray,
    *,
    out_path: str | Path,
    num_boost_round: int = 80,
    seed: int = 42,
) -> dict[str, Any]:
    assert X.shape[1] == len(FEATURE_NAMES), f"Expected {len(FEATURE_NAMES)} features, got {X.shape[1]}"

    n = X.shape[0]
    split = int(n * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=num_boost_round,
        learning_rate=0.06,
        num_leaves=31,
        subsample_for_bin=50000,
        min_child_samples=15,
        random_state=seed,
        verbosity=-1,
    )
    clf.fit(X_train, y_train)

    val_probs = clf.predict_proba(X_val)[:, 1]
    val_auc = float(roc_auc_score(y_val, val_probs)) if len(np.unique(y_val)) > 1 else 0.5
    val_ndcg = compute_ndcg_at_k(y_val.astype(np.float32), val_probs.astype(np.float32), k=10)

    initial_types = [("float_input", FloatTensorType([None, len(FEATURE_NAMES)]))]
    onnx_model = convert_lightgbm(
        clf,
        initial_types=initial_types,
        target_opset=15,
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(onnx_model.SerializeToString())

    metrics = {
        "n_train": len(X_train),
        "n_val": len(X_val),
        "val_auc": round(val_auc, 4),
        "val_ndcg_10": round(val_ndcg, 4),
        "model_size_bytes": int(out.stat().st_size),
        "onnx_path": str(out),
        "features": FEATURE_NAMES,
    }
    meta_path = out.with_suffix(".json")
    meta_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def upload_onnx_to_minio(
    local_path: str | Path,
    *,
    endpoint: str,
    access_key: str,
    secret_key: str,
    bucket: str,
    key: str,
) -> str:
    import boto3

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
    )
    existing = [b["Name"] for b in s3.list_buckets().get("Buckets", [])]
    if bucket not in existing:
        s3.create_bucket(Bucket=bucket)
    s3.upload_file(str(local_path), bucket, key)
    return f"s3://{bucket}/{key}"


if __name__ == "__main__":
    X, y = generate_synthetic_training_data(n_samples=6000, seed=42)
    target = os.getenv("LOCAL_ONNX_PATH", "artifacts/lgbm_ranker_int8.onnx")
    res = train_and_export_onnx(X, y, out_path=target, num_boost_round=80)
    print(json.dumps(res, indent=2))
