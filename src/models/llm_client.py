from __future__ import annotations

import json
import os
import socket
import urllib.error
import urllib.request

from src.common.config import env_value, load_config


class LLMClient:
    def __init__(self, config_path: str = "configs/config.yaml") -> None:
        cfg = load_config(config_path)
        llm_cfg = cfg["llm"]
        self.base_url = env_value(llm_cfg.get("base_url_env"))
        self.api_key = env_value(llm_cfg.get("api_key_env"))
        self.model = env_value(llm_cfg.get("model_env"), llm_cfg.get("default_model"))
        self.fallback_models = list(llm_cfg.get("fallback_models", []))
        self.temperature = float(llm_cfg.get("temperature", 0.1))
        self.max_tokens = int(llm_cfg.get("max_tokens", 1400))
        self.timeout = int(llm_cfg.get("timeout_sec", 30))
        self.last_error: str | None = None
        self.last_model_used: str | None = None

    @property
    def enabled(self) -> bool:
        if os.getenv("LLM_DISABLE", "").lower() in {"1", "true", "yes"}:
            return False
        return bool(self.base_url and self.api_key and self.model)

    def chat(self, messages: list[dict[str, str]]) -> str | None:
        if not self.enabled:
            return None
        models = [self.model] + [m for m in self.fallback_models if m != self.model]
        for model in models:
            answer = self._chat_once(messages, model)
            if answer:
                self.last_model_used = model
                return answer
        return None

    def _chat_once(self, messages: list[dict[str, str]], model: str) -> str | None:
        endpoint = self.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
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
            try:
                body = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                body = ""
            self.last_error = f"HTTP {exc.code} for model {model}: {body}"
            return None
        except (
            urllib.error.URLError,
            KeyError,
            json.JSONDecodeError,
            TimeoutError,
            socket.timeout,
            OSError,
        ) as exc:
            self.last_error = f"{type(exc).__name__} for model {model}: {exc}"
            return None
