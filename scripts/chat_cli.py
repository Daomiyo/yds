from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive local chat client for /chat API.")
    parser.add_argument("--url", default="http://127.0.0.1:8000/chat")
    parser.add_argument("--session-id", default=f"local_cli_{uuid.uuid4().hex[:8]}")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    load_config(args.config)
    token = os.getenv("KAFU_API_TOKEN")
    if not token:
        raise SystemExit("Missing KAFU_API_TOKEN. 请在 .env.local 或当前终端中配置本地 API token。")
    print("本地客服智能体对话客户端")
    print(f"API: {args.url}")
    print(f"session_id: {args.session_id}")
    print("输入问题后回车；输入 exit / quit / 退出 结束。\n")

    with httpx.Client(trust_env=False, timeout=90) as client:
        while True:
            try:
                question = input("你：").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n已退出。")
                return
            if not question:
                continue
            if question.lower() in {"exit", "quit"} or question in {"退出", "结束"}:
                print("已退出。")
                return

            try:
                resp = client.post(
                    args.url,
                    headers={"Authorization": f"Bearer {token}"},
                    json={"question": question, "session_id": args.session_id},
                )
                print(f"HTTP {resp.status_code}")
                data = resp.json()
                if resp.status_code != 200:
                    print(json.dumps(data, ensure_ascii=False, indent=2))
                    continue
                print("智能体：")
                print(data["data"]["answer"])
                print()
            except Exception as exc:
                print(f"请求失败：{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
