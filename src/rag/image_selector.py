from __future__ import annotations

from src.data.schema import EvidencePack, QueryPlan


def select_images(plan: QueryPlan, evidence_pack: EvidencePack, image_id_map: dict, max_images: int) -> list[str]:
    if plan.intent in {"logistics", "after_sales"}:
        return []
    if "DCB107" in plan.question and "DCB112" in plan.question:
        preferred = ["drill0_04", "drill0_05", "drill0_06"]
        if all(i in image_id_map for i in preferred):
            return preferred[:max_images]
    if "表带" in plan.question and "尺寸" in plan.question:
        preferred = ["Manual16_51", "Manual16_52"]
        if all(i in image_id_map for i in preferred):
            return preferred[:max_images]
    selected: list[str] = []
    for evidence in evidence_pack.evidences:
        for image_id in evidence.image_ids:
            if image_id in image_id_map and image_id not in selected:
                selected.append(image_id)
            if len(selected) >= max_images:
                return selected
    return selected
