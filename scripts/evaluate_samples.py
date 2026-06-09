from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.agent.agent import CustomerServiceAgent


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--samples", default="data/eval/official_samples.jsonl")
    parser.add_argument("--output", default="data/eval/latest_eval.jsonl")
    args = parser.parse_args()

    agent = CustomerServiceAgent(args.config)
    samples = read_jsonl(Path(args.samples))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    image_hits = 0
    text_hits = 0
    rows = []
    for sample in samples:
        result = agent.answer(sample["question"], session_id=f"eval_{sample['id']}")
        answer = result["answer"]
        images = result.get("image_ids", [])
        expected_images = sample.get("expected_images", [])
        must_contain = sample.get("must_contain", [])
        image_ok = all(image_id in images for image_id in expected_images)
        text_ok = all(term in answer for term in must_contain)
        image_hits += int(image_ok)
        text_hits += int(text_ok)
        rows.append(
            {
                "id": sample["id"],
                "question": sample["question"],
                "answer": answer,
                "image_ids": images,
                "image_ok": image_ok,
                "text_ok": text_ok,
                "confidence": result.get("confidence", 0),
                "evidence_ids": result.get("evidence_ids", []),
                "llm_used": result.get("llm_used", False),
            }
        )

    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "count": len(samples),
        "image_hit_rate": image_hits / max(1, len(samples)),
        "text_hit_rate": text_hits / max(1, len(samples)),
        "output": str(out_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
