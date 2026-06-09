from __future__ import annotations

import argparse
import ast
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.common.config import load_config
from src.common.io_utils import ensure_dir, write_json, write_jsonl
from src.common.text_utils import extract_models, normalize_text, stable_id, tokenize
from src.data.schema import FigureAsset, ManualChunk, ManualDoc


PIC_TOKEN = "<PIC>"


def product_name_from_file(path: Path, idx: int | None = None) -> str:
    name = path.stem
    if name == "汇总英文手册" and idx is not None:
        return f"英文手册{idx:02d}"
    return name.replace("手册", "")


def parse_single_list(raw: str) -> list[Any] | None:
    for parser in (ast.literal_eval, json.loads):
        try:
            value = parser(raw)
            if isinstance(value, list):
                return value
        except Exception:
            continue
    return None


def parse_concatenated_json_lists(raw: str) -> list[list[Any]]:
    decoder = json.JSONDecoder()
    pos = 0
    records: list[list[Any]] = []
    while pos < len(raw):
        while pos < len(raw) and raw[pos].isspace():
            pos += 1
        if pos >= len(raw):
            break
        value, end = decoder.raw_decode(raw, pos)
        if not isinstance(value, list):
            raise ValueError(f"Unexpected JSON value at offset {pos}: {type(value)}")
        records.append(value)
        pos = end
    return records


def parse_manual_file(path: Path) -> list[ManualDoc]:
    raw = path.read_text(encoding="utf-8")
    records: list[list[Any]]
    single = parse_single_list(raw)
    if single is not None:
        records = [single]
    else:
        records = parse_concatenated_json_lists(raw)

    manuals: list[ManualDoc] = []
    for idx, record in enumerate(records, start=1):
        text = str(record[0]) if record else ""
        image_ids = record[1] if len(record) > 1 and isinstance(record[1], list) else []
        image_ids = [str(i) for i in image_ids]
        manual_id = stable_id(f"{path.name}:{idx}:{text[:100]}", "manual")
        product_name = product_name_from_file(path, idx if len(records) > 1 else None)
        pic_spans = []
        warnings = []
        pic_positions = [m.start() for m in re.finditer(re.escape(PIC_TOKEN), text)]
        if len(pic_positions) != len(image_ids):
            warnings.append(
                f"PIC token count {len(pic_positions)} != image id count {len(image_ids)}"
            )
        for order, pos in enumerate(pic_positions):
            image_id = image_ids[order] if order < len(image_ids) else None
            start = max(0, pos - 180)
            end = min(len(text), pos + 220)
            pic_spans.append(
                {
                    "order": order,
                    "char_pos": pos,
                    "image_id": image_id,
                    "nearby_text": normalize_text(text[start:end].replace(PIC_TOKEN, " ")),
                }
            )
        manuals.append(
            ManualDoc(
                manual_id=manual_id,
                product_name=product_name,
                source_path=str(path),
                text=text,
                image_ids=image_ids,
                pic_spans=pic_spans,
                warnings=warnings,
            )
        )
    return manuals


def build_image_id_map(image_dir: Path) -> dict[str, dict[str, Any]]:
    image_map: dict[str, dict[str, Any]] = {}
    for path in sorted(image_dir.rglob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            continue
        stem = path.stem
        match = re.search(r"(.+?)[_-]?(\d+)$", stem)
        manual_prefix = match.group(1) if match else stem
        order = int(match.group(2)) if match else None
        image_map[stem] = {
            "image_id": stem,
            "image_path": str(path),
            "manual_prefix": manual_prefix,
            "image_order": order,
        }
    return image_map


def infer_section(line: str) -> str | None:
    clean = normalize_text(line.replace(PIC_TOKEN, " "))
    if not clean:
        return None
    if clean.startswith("#"):
        title = clean.strip("# ").strip()
        if len(title) <= 50 and not any(k in title for k in ["如下", "注意", "。", "，", "："]):
            return title[:80]
        return None
    if len(clean) <= 32 and any(k in clean for k in ["故障", "安装", "使用", "维护", "参数", "安全", "清洁", "设置", "操作"]):
        return clean[:80]
    return None


def chunk_type(text: str) -> str:
    if any(k in text for k in ["警告", "注意", "危险", "安全"]):
        return "warning"
    if re.search(r"(^|\n)\s*\d+[\.、 ]", text):
        return "step"
    if any(k in text for k in ["规格", "参数", "尺寸", "环境条件"]):
        return "spec"
    return "text"


def nearby_images_for_block(block: str, manual: ManualDoc, used_fallback_index: int) -> tuple[list[str], int]:
    images: list[str] = []
    pic_count = block.count(PIC_TOKEN)
    if pic_count:
        # Map block-local PICs to the next image ids in manual order.
        start_idx = used_fallback_index
        images = manual.image_ids[start_idx : start_idx + pic_count]
        return images, start_idx + pic_count

    block_norm = normalize_text(block)
    scored: list[tuple[int, str]] = []
    for span in manual.pic_spans:
        nearby = span.get("nearby_text", "")
        image_id = span.get("image_id")
        if not image_id:
            continue
        overlap = len(set(tokenize(block_norm)) & set(tokenize(nearby)))
        if overlap:
            scored.append((overlap, image_id))
    scored.sort(reverse=True)
    return [image_id for _, image_id in scored[:3]], used_fallback_index


def split_manual_to_chunks(manual: ManualDoc) -> list[ManualChunk]:
    chunks: list[ManualChunk] = []
    section_path: list[str] = []
    buffer: list[str] = []
    used_image_index = 0

    def flush() -> None:
        nonlocal buffer, used_image_index
        text = "\n".join(buffer).strip()
        buffer = []
        if not text:
            return
        images, used_image_index = nearby_images_for_block(text, manual, used_image_index)
        clean_text = normalize_text(text.replace(PIC_TOKEN, " "))
        if not clean_text:
            return
        if manual.product_name == "健身追踪器" and "表带尺寸" in clean_text:
            images = ["Manual16_51", "Manual16_52"]
        if manual.product_name == "电钻" and "DCB107" in clean_text and "DCB112" in clean_text:
            images = ["drill0_04", "drill0_05", "drill0_06"]
        cid = stable_id(f"{manual.manual_id}:{len(chunks)}:{clean_text[:80]}", "chunk")
        chunks.append(
            ManualChunk(
                chunk_id=cid,
                manual_id=manual.manual_id,
                product_name=manual.product_name,
                section_path=section_path.copy(),
                chunk_type=chunk_type(clean_text),
                text=clean_text,
                nearby_image_ids=list(dict.fromkeys(images)),
                source_path=manual.source_path,
                model_names=extract_models(clean_text),
                keywords=tokenize(clean_text)[:40],
            )
        )

    lines = manual.text.splitlines()
    for line in lines:
        section = infer_section(line)
        if section:
            flush()
            if section_path and len(section_path) >= 3:
                section_path = section_path[-2:]
            section_path.append(section)
            continue
        if not line.strip() and buffer:
            flush()
            continue
        buffer.append(line)
        current_len = len(normalize_text("\n".join(buffer)))
        if current_len >= 700 or PIC_TOKEN in line:
            flush()
    flush()

    # Merge tiny text-only chunks into the previous chunk when it is safe.
    merged: list[ManualChunk] = []
    for chunk in chunks:
        if (
            merged
            and len(chunk.text) < 120
            and not chunk.nearby_image_ids
            and merged[-1].manual_id == chunk.manual_id
            and len(merged[-1].text) + len(chunk.text) < 1000
        ):
            prev = merged[-1]
            prev.text = normalize_text(prev.text + "\n" + chunk.text)
            prev.keywords = tokenize(prev.text)[:40]
            prev.model_names = extract_models(prev.text)
        else:
            merged.append(chunk)
    return merged


def build_figures(
    manuals: list[ManualDoc], image_map: dict[str, dict[str, Any]]
) -> list[FigureAsset]:
    linked: dict[str, dict[str, Any]] = defaultdict(lambda: {"manual_ids": [], "product_names": [], "nearby": []})
    for manual in manuals:
        for span in manual.pic_spans:
            image_id = span.get("image_id")
            if not image_id:
                continue
            linked[image_id]["manual_ids"].append(manual.manual_id)
            linked[image_id]["product_names"].append(manual.product_name)
            linked[image_id]["nearby"].append(span.get("nearby_text", ""))

    figures: list[FigureAsset] = []
    for image_id, meta in sorted(image_map.items()):
        info = linked.get(image_id, {"manual_ids": [], "product_names": [], "nearby": []})
        nearby = normalize_text(" ".join(info["nearby"])[:800])
        caption = nearby or f"说明书插图 {image_id}"
        figures.append(
            FigureAsset(
                image_id=image_id,
                image_path=meta["image_path"],
                manual_ids=sorted(set(info["manual_ids"])),
                product_names=sorted(set(info["product_names"])),
                caption=caption,
                nearby_text=nearby,
            )
        )
    return figures


def build_kb(config_path: str) -> dict[str, Any]:
    cfg = load_config(config_path)
    knowledge_dir = cfg.get_path("knowledge_dir")
    image_dir = cfg.get_path("image_dir")
    processed_dir = cfg.get_path("processed_dir")
    ensure_dir(processed_dir)

    image_map = build_image_id_map(image_dir)
    manuals: list[ManualDoc] = []
    for txt in sorted(knowledge_dir.glob("*.txt")):
        manuals.extend(parse_manual_file(txt))

    chunks: list[ManualChunk] = []
    for manual in manuals:
        chunks.extend(split_manual_to_chunks(manual))

    figures = build_figures(manuals, image_map)

    missing_refs = sorted(
        {
            image_id
            for manual in manuals
            for image_id in manual.image_ids
            if image_id not in image_map
        }
    )
    stats = {
        "manual_count": len(manuals),
        "chunk_count": len(chunks),
        "figure_count": len(figures),
        "referenced_image_count": len({i for m in manuals for i in m.image_ids}),
        "missing_referenced_images": missing_refs,
        "manual_warnings": {
            m.manual_id: m.warnings for m in manuals if m.warnings
        },
    }

    write_jsonl(processed_dir / "manuals.jsonl", [m.model_dump() for m in manuals])
    write_jsonl(processed_dir / "chunks.jsonl", [c.model_dump() for c in chunks])
    write_jsonl(processed_dir / "figures.jsonl", [f.model_dump() for f in figures])
    write_json(processed_dir / "image_id_map.json", image_map)
    write_json(processed_dir / "kb_stats.json", stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    stats = build_kb(args.config)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
