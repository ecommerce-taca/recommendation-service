from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence

VECTOR_DIMS = 384
_TOKEN_RE = re.compile(r"[0-9a-zA-ZÀ-ỹ]+", re.UNICODE)


class TextEmbedder:
    """384d L2-normalized text embedder."""

    def __init__(self, backend: str = "auto", model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2") -> None:
        self.backend = backend
        self.model_name = model_name
        self._st_model = None
        if backend in ("auto", "minilm"):
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
                self._st_model = SentenceTransformer(model_name)
                self.backend = "minilm"
            except Exception:
                self.backend = "hash"

    def embed(self, text: str) -> list[float]:
        if self._st_model is not None:
            vec = self._st_model.encode(text, normalize_embeddings=True)
            return [float(x) for x in vec]
        return self._hash_embed(text)

    def embed_product(self, title: str, category_name: str = "", brand: str = "", short_attributes: str = "") -> list[float]:
        joined = f"{title} | {category_name} | {brand} | {short_attributes}".strip(" |")
        return self.embed(joined)

    def _hash_embed(self, text: str) -> list[float]:
        vec = [0.0] * VECTOR_DIMS
        tokens = [t.lower() for t in _TOKEN_RE.findall(text or "")]
        if not tokens:
            vec[0] = 1.0
            return vec
        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 2.0))
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append((f"g:{tok[i:i+3]}", 0.5))
        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % VECTOR_DIMS
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec))
        if norm <= 1e-12:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]


def compute_session_vector(vectors: Sequence[Sequence[float]], decay: float = 0.85) -> list[float] | None:
    """Compute exponentially decayed L2-normalized session vector (newest first)."""
    valid = [v for v in vectors if v and len(v) == VECTOR_DIMS]
    if not valid:
        return None
    acc = [0.0] * VECTOR_DIMS
    w_sum = 0.0
    for i, vec in enumerate(valid[:20]):
        w = decay ** i
        w_sum += w
        for d in range(VECTOR_DIMS):
            acc[d] += w * float(vec[d])
    if w_sum <= 0:
        return None
    acc = [v / w_sum for v in acc]
    norm = math.sqrt(sum(v * v for v in acc))
    if norm <= 1e-12:
        return None
    return [v / norm for v in acc]
