from __future__ import annotations

import os
from typing import Any

from src.common.config import load_config
from src.common.text_utils import tokenize
from src.data.schema import Evidence, QueryPlan


class EvidenceReranker:
    def __init__(self, config_path: str = "configs/config.yaml") -> None:
        cfg = load_config(config_path)
        rerank_cfg = cfg.get("reranker", {})
        self.provider = rerank_cfg.get("provider", "lexical")
        self.top_k = int(rerank_cfg.get("top_k", 6))
        self.model_name = os.getenv(rerank_cfg.get("model_name_env", ""), "")
        self.model: Any | None = None
        self._load_model()

    def _load_model(self) -> None:
        if self.provider not in {"sentence_transformers", "qwen", "bge"}:
            return
        if not self.model_name:
            return
        try:
            from sentence_transformers import CrossEncoder

            self.model = CrossEncoder(self.model_name)
        except Exception:
            self.model = None

    def rerank(self, plan: QueryPlan, evidences: list[Evidence]) -> list[Evidence]:
        if not evidences:
            return evidences
        if self.model is not None:
            pairs = [(plan.question, ev.text) for ev in evidences]
            scores = self.model.predict(pairs)
            for ev, score in zip(evidences, scores):
                ev.score = float(score)
            return sorted(evidences, key=lambda ev: ev.score, reverse=True)[: self.top_k]
        return self._lexical_rerank(plan, evidences)[: self.top_k]

    def _lexical_rerank(self, plan: QueryPlan, evidences: list[Evidence]) -> list[Evidence]:
        qtokens = set(tokenize(plan.question))
        for ev in evidences:
            text = " ".join(ev.section_path) + " " + ev.text + " " + " ".join(ev.image_ids)
            overlap = len(qtokens & set(tokenize(text)))
            image_bonus = min(3, len(ev.image_ids)) * 0.15
            product_bonus = 0.5 if plan.product_name and plan.product_name == ev.product_name else 0.0
            ev.score = ev.score + overlap * 0.25 + image_bonus + product_bonus
        return sorted(evidences, key=lambda ev: ev.score, reverse=True)
