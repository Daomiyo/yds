from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def load_local_env(root_dir: Path) -> None:
    for name in (".env.local", ".env"):
        path = root_dir / name
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip().lstrip("\ufeff")
                value = value.strip().strip('"').strip("'")
                os.environ.setdefault(key, value)


class Config(dict):
    @property
    def root_dir(self) -> Path:
        return Path(self["_root_dir"])

    def get_path(self, key: str) -> Path:
        env_name = self.get("path_env", {}).get(key)
        raw = os.getenv(env_name) if env_name else None
        if not raw:
            raw = self["paths"][key]
        path = Path(raw)
        if not path.is_absolute():
            path = self.root_dir / path
        return path.resolve()


def load_config(config_path: str | Path = "configs/config.yaml") -> Config:
    path = Path(config_path)
    if not path.is_absolute():
        path = Path.cwd() / path
    with path.open("r", encoding="utf-8") as f:
        data: dict[str, Any] = yaml.safe_load(f)
    cfg = Config(data)
    cfg["_config_path"] = str(path.resolve())
    cfg["_root_dir"] = str(path.parent.parent.resolve())
    load_local_env(cfg.root_dir)
    return cfg


def env_value(name: str | None, default: str | None = None) -> str | None:
    if not name:
        return default
    return os.getenv(name, default)


if __name__ == "__main__":
    cfg = load_config()
    print("project:", cfg["project"]["name"])
    print("knowledge_dir:", cfg.get_path("knowledge_dir"))
