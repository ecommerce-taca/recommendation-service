from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np


class OnnxRankerHolder:
    """Thread-safe atomic pointer hot-swap holder for ONNX Runtime InferenceSession."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[str, tuple[str, object]] = {}  # placement -> (version, session)

    def load_local(self, placement: str, version: str, onnx_path: str | Path) -> bool:
        p = Path(onnx_path)
        if not p.exists() or p.stat().st_size == 0:
            return False
        import onnxruntime as ort

        ort.set_default_logger_severity(3)
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        with self._lock:
            self._sessions[placement.upper()] = (version, sess)
        return True

    def is_loaded(self, placement: str | None = None) -> bool:
        with self._lock:
            if placement:
                return placement.upper() in self._sessions or "GLOBAL" in self._sessions
            return bool(self._sessions)

    def active_version(self, placement: str) -> str:
        with self._lock:
            entry = self._sessions.get(placement.upper()) or self._sessions.get("GLOBAL")
            return entry[0] if entry else "heuristic_baseline_v1"

    def predict_pcvr(self, placement: str, X: np.ndarray) -> np.ndarray:
        if X.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)
        with self._lock:
            entry = self._sessions.get(placement.upper()) or self._sessions.get("GLOBAL")
        if entry is not None:
            _, sess = entry
            inp_name = sess.get_inputs()[0].name  # type: ignore[attr-defined]
            outputs = sess.run(None, {inp_name: X.astype(np.float32)})  # type: ignore[attr-defined]
            probs = outputs[1] if len(outputs) > 1 else outputs[0]
            if isinstance(probs, list):
                return np.array([float(row.get(1, row.get("1", 0.1))) for row in probs], dtype=np.float32)
            arr = np.asarray(probs, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                return np.clip(arr[:, 1], 1e-4, 0.9999)
            return np.clip(arr.reshape(-1), 1e-4, 0.9999)

        # Deterministic heuristic fallback matching §3.2 signal weights when no ONNX loaded
        cosine = X[:, 8]
        rating = (X[:, 6] - 4.0) / 1.0
        disc = X[:, 5] / 100.0
        cvr7 = X[:, 7]
        cooccur = np.log1p(np.maximum(X[:, 11], 0.0)) * 0.25
        same_cat = X[:, 10]
        logit = -1.6 + 1.8 * cosine + 0.45 * rating + 0.8 * disc + 6.0 * cvr7 + cooccur + 0.4 * same_cat
        return (1.0 / (1.0 + np.exp(-np.clip(logit, -10.0, 10.0)))).astype(np.float32)


def load_from_minio_if_exists(
    holder: OnnxRankerHolder,
    *,
    placement: str,
    version: str,
    endpoint: str,
    access_key: str,
    secret_key: str,
    bucket: str,
    key: str,
    target_dir: str = "artifacts",
) -> bool:
    try:
        import boto3
        os.makedirs(target_dir, exist_ok=True)
        local_file = os.path.join(target_dir, f"{placement.lower()}_{version}.onnx")
        s3 = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
        )
        s3.download_file(bucket, key, local_file)
        return holder.load_local(placement, version, local_file)
    except Exception:
        return False
