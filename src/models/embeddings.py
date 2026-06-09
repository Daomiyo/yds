from __future__ import annotations

import hashlib
import math
import os
from collections import Counter
from typing import Any

from src.common.config import load_config


def stable_hash_vector(tokens: list[str], dim: int) -> dict[str, float]:
    counts: Counter[int] = Counter()
    for token in tokens:
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        counts[int(digest[:8], 16) % dim] += 1
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    return {str(k): v / norm for k, v in counts.items()}


class EmbeddingProvider:
    def __init__(self, config_path: str = "configs/config.yaml") -> None:
        cfg = load_config(config_path)
        self.cfg = cfg
        emb_cfg = cfg.get("embedding", {})
        self.provider = emb_cfg.get("provider", "stable_hashing")
        self.dim = int(emb_cfg.get("dim", 2048))
        self.normalize = bool(emb_cfg.get("normalize", True))
        self.model_name = os.getenv(emb_cfg.get("model_name_env", ""), "")
        self.model: Any | None = None
        self._load_model()

    def _load_model(self) -> None:
        if self.provider not in {"sentence_transformers", "qwen", "bge"}:
            return
        if not self.model_name:
            return
        try:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(self.model_name)
        except Exception:
            self.model = None

    @property
    def is_neural(self) -> bool:
        return self.model is not None

    def encode_texts(self, texts: list[str]) -> list[list[float]]:
        if self.model is not None:
            vectors = self.model.encode(
                texts,
                normalize_embeddings=self.normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return vectors.astype("float32").tolist()
        raise RuntimeError("No neural embedding model is loaded")
