from __future__ import annotations

import json
from pathlib import Path

from src.data.build_kb import build_kb
from src.indexes.build_indexes import build_indexes


def test_build_kb_outputs_expected_assets() -> None:
    stats = build_kb("configs/config.yaml")
    assert stats["manual_count"] == 40
    assert stats["figure_count"] == 2608
    assert stats["missing_referenced_images"] == []

    image_map = json.loads(Path("data/processed/image_id_map.json").read_text(encoding="utf-8"))
    for image_id in ["drill0_04", "drill0_05", "drill0_06", "Manual16_51", "Manual16_52"]:
        assert image_id in image_map


def test_build_indexes() -> None:
    stats = build_indexes("configs/config.yaml")
    assert stats["chunk_count"] > 1000
    assert stats["policy_count"] == 3
    assert Path("data/indexes/index.json").exists()
