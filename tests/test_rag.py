from __future__ import annotations

from src.rag.image_selector import select_images
from src.rag.query_analyzer import analyze_query
from src.rag.retriever import Retriever


def test_drill_dcb_images_hit() -> None:
    retriever = Retriever("configs/config.yaml")
    plan = analyze_query("我的 DCB107 或 DCB112 型号电钻指示灯闪烁时，这些闪烁标识代表什么含义？")
    pack = retriever.retrieve(plan)
    images = select_images(plan, pack, retriever.image_id_map, 3)
    assert plan.product_name == "电钻"
    assert images == ["drill0_04", "drill0_05", "drill0_06"]


def test_tracker_band_size_images_hit() -> None:
    retriever = Retriever("configs/config.yaml")
    plan = analyze_query("我想更换健身追踪器的表带，有其他尺寸可选吗？")
    pack = retriever.retrieve(plan)
    images = select_images(plan, pack, retriever.image_id_map, 3)
    assert "Manual16_51" in images
    assert "Manual16_52" in images


def test_policy_route_no_images() -> None:
    retriever = Retriever("configs/config.yaml")
    plan = analyze_query("物流一直显示待揽收，是什么原因？")
    pack = retriever.retrieve(plan)
    images = select_images(plan, pack, retriever.image_id_map, 3)
    assert plan.intent == "logistics"
    assert images == []
    assert "待揽收" in pack.evidences[0].text
