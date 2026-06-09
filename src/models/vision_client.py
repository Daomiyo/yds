from __future__ import annotations

import json
import os
import socket
import urllib.error
import urllib.request

from src.common.config import env_value, load_config


class VisionClient:
    def __init__(self, config_path: str = "configs/config.yaml") -> None:
        cfg = load_config(config_path)
        vision_cfg = cfg.get("vision", {})
        self.provider = vision_cfg.get("provider", "none")
        self.base_url = env_value(vision_cfg.get("base_url_env"))
        self.api_key = env_value(vision_cfg.get("api_key_env"))
        self.model = env_value(vision_cfg.get("model_env"), vision_cfg.get("default_model"))
        self.timeout = int(vision_cfg.get("timeout_sec", 30))
        self.max_description_chars = int(vision_cfg.get("max_description_chars", 800))
        self.last_error: str | None = None

    @property
    def enabled(self) -> bool:
        if os.getenv("VISION_DISABLE", "").lower() in {"1", "true", "yes"}:
            return False
        return self.provider in {"openai_compatible", "api"} and bool(
            self.base_url and self.api_key and self.model
        )

    def describe_images(self, images: list[str], question: str) -> tuple[str, list[str]]:
        descriptions: list[str] = []
        errors: list[str] = []
        for image in images:
            desc = self._describe_once(image, question)
            if desc:
                descriptions.append(desc[: self.max_description_chars])
            elif self.last_error:
                errors.append(self.last_error)
        return "\n".join(descriptions), errors

    def _describe_once(self, image: str, question: str) -> str | None:
        if not self.enabled:
            return None
        endpoint = self.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "请用中文描述这张客服咨询图片中的产品、部件、文字、图标、"
                                f"故障线索，并关注用户问题：{question}"
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": image}},
                    ],
                }
            ],
            "temperature": 0,
            "max_tokens": 500,
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            self.last_error = f"VISION HTTP {exc.code}: {body}"
            return None
        except (
            urllib.error.URLError,
            KeyError,
            json.JSONDecodeError,
            TimeoutError,
            socket.timeout,
            OSError,
        ) as exc:
            self.last_error = f"VISION {type(exc).__name__}: {exc}"
            return None
