from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.common.config import load_config
from src.common.io_utils import ensure_dir, read_json, read_jsonl, write_json, write_jsonl
from src.common.text_utils import tokenize
from src.models.embeddings import EmbeddingProvider, stable_hash_vector


POLICIES = [
    {
        "policy_id": "logistics_town_delivery",
        "intent": "logistics",
        "title": "乡镇配送与运费时效",
        "question_patterns": ["能送到乡镇吗", "乡镇配送", "额外运费", "多久能到"],
        "answer_basis": "您好，我们的商品支持送到大部分乡镇，具体能否送达取决于您的收货地址。送到乡镇一般不需要额外加运费，和市区运费一致；物流时效会比市区稍慢，正常情况下下单后 48 小时发货，乡镇地区 3-5 天可收到，偏远乡镇可能需要 5-7 天。",
    },
    {
        "policy_id": "logistics_wait_pickup",
        "intent": "logistics",
        "title": "物流待揽收",
        "question_patterns": ["待揽收", "一直不揽收", "快递没取件", "物流不动"],
        "answer_basis": "您好，物流显示待揽收通常表示商品已打包完成，正在等待快递员上门取件，一般 24 小时内会完成揽收。若超过 24 小时仍未揽收，您可以联系客服，我们会催促快递方尽快上门。",
    },
    {
        "policy_id": "after_sales_repair_repeat_fault",
        "intent": "after_sales",
        "title": "维修后短期内同故障复现",
        "question_patterns": ["维修后又坏", "同样故障", "维修不彻底", "不到10天", "不到 10 天"],
        "answer_basis": "您好，非常抱歉给您带来困扰。维修后短期内出现同样故障，且确认是上次维修不彻底导致的，属于维修失误，支持免费重新维修，并延长维修质保期。请您提供维修单号和商品故障描述，我们会尽快安排专业维修人员处理。",
    },
]


def sparse_hash_vector(tokens: list[str], dim: int) -> dict[str, float]:
    return stable_hash_vector(tokens, dim)


def build_indexes(config_path: str) -> dict[str, Any]:
    cfg = load_config(config_path)
    processed_dir = cfg.get_path("processed_dir")
    index_dir = cfg.get_path("index_dir")
    ensure_dir(index_dir)

    chunks = read_jsonl(processed_dir / "chunks.jsonl")
    figures = read_jsonl(processed_dir / "figures.jsonl")
    image_map = read_json(processed_dir / "image_id_map.json")
    dim = int(cfg["embedding"]["dim"])
    embedder = EmbeddingProvider(config_path)

    doc_tokens: list[list[str]] = []
    df: Counter[str] = Counter()
    for chunk in chunks:
        tokens = tokenize(" ".join(chunk.get("section_path", [])) + " " + chunk["text"])
        doc_tokens.append(tokens)
        df.update(set(tokens))
    avgdl = sum(len(t) for t in doc_tokens) / max(1, len(doc_tokens))

    chunk_texts = [
        " ".join(chunk.get("section_path", [])) + " " + chunk["text"] for chunk in chunks
    ]
    neural_vectors: list[list[float]] | None = None
    if embedder.is_neural:
        neural_vectors = embedder.encode_texts(chunk_texts)

    chunk_index = []
    for chunk, tokens in zip(chunks, doc_tokens):
        row = {
            **chunk,
            "_tokens": tokens,
            "_token_counts": dict(Counter(tokens)),
            "_hash_vector": sparse_hash_vector(tokens, dim),
        }
        chunk_index.append(row)

    if neural_vectors is not None:
        for row, vector in zip(chunk_index, neural_vectors):
            row["_dense_vector"] = vector

    figure_index = []
    for fig in figures:
        text = " ".join(
            [
                fig.get("image_id", ""),
                " ".join(fig.get("product_names", [])),
                fig.get("caption", ""),
                fig.get("nearby_text", ""),
            ]
        )
        tokens = tokenize(text)
        figure_index.append(
            {
                **fig,
                "_tokens": tokens,
                "_hash_vector": sparse_hash_vector(tokens, dim),
            }
        )

    policies = []
    for p in POLICIES:
        text = p["title"] + " " + " ".join(p["question_patterns"]) + " " + p["answer_basis"]
        tokens = tokenize(text)
        policies.append({**p, "_tokens": tokens, "_hash_vector": sparse_hash_vector(tokens, dim)})

    index = {
        "config": {
            "dim": dim,
            "avgdl": avgdl,
            "doc_count": len(chunks),
            "embedding_provider": cfg["embedding"].get("provider", "stable_hashing"),
            "neural_dense": bool(neural_vectors is not None),
        },
        "df": dict(df),
        "chunks": chunk_index,
        "figures": figure_index,
        "policies": policies,
        "image_id_map": image_map,
    }
    write_json(index_dir / "index.json", index)
    write_jsonl(processed_dir / "policies.jsonl", policies)
    return {
        "chunk_count": len(chunk_index),
        "figure_count": len(figure_index),
        "policy_count": len(policies),
        "avgdl": avgdl,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    stats = build_indexes(args.config)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
