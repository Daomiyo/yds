from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent.agent import CustomerServiceAgent
from src.common.config import load_config


QUESTIONS = [
    "我想更换健身追踪器的表带，有其他尺寸可选吗？",
    "物流一直显示待揽收，是什么原因？",
]


def require_env() -> None:
    missing = [k for k in ["LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"] if not os.getenv(k)]
    if missing:
        raise SystemExit(
            "Missing env vars: "
            + ", ".join(missing)
            + "\n请先在当前终端设置这些环境变量；脚本不会读取或打印明文 API Key。"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--session-id", default="qwen_smoke")
    args = parser.parse_args()

    load_config(args.config)
    require_env()
    agent = CustomerServiceAgent(args.config)
    print(
        json.dumps(
            {
                "base_url": os.getenv("LLM_BASE_URL"),
                "model": os.getenv("LLM_MODEL"),
                "api_key": "***",
            },
            ensure_ascii=False,
        )
    )

    for question in QUESTIONS:
        result = agent.answer(question, session_id=args.session_id)
        print("\nQUESTION:", question)
        print("LLM_USED:", result["llm_used"], "MODEL:", result["llm_model"])
        print("INTENT:", result["intent"], "IMAGES:", result["image_ids"])
        print("ANSWER:", result["answer"])
        if not result["llm_used"]:
            raise SystemExit("Qwen smoke failed: answer fell back to local generator.")


if __name__ == "__main__":
    main()
