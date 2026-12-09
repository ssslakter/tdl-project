import os
from pathlib import Path
from typing import Any

import tomllib

ROOT = Path(__file__).resolve().parents[2]


def load_config() -> dict[str, Any]:
    """[data] from configs/common.toml. OPENAI_BASE_URL, OPENAI_API_KEY, and OPENAI_MODEL override the file."""
    with (ROOT / "configs" / "common.toml").open("rb") as handle:
        raw: dict[str, Any] = tomllib.load(handle)

    cfg = raw.get("data")
    if not isinstance(cfg, dict):
        raise ValueError("configs/common.toml must contain a [data] table")

    openai = cfg.setdefault("openai", {})
    openai["base_url"] = _env("OPENAI_BASE_URL", str(openai.get("base_url", "http://127.0.0.1:8000/v1")))
    openai["api_key"] = _env("OPENAI_API_KEY", str(openai.get("api_key", ""))) or "EMPTY"
    openai["model"] = _env("OPENAI_MODEL", str(openai.get("model", "default")))
    return cfg


def repo_path(rel: str) -> Path:
    return ROOT / rel


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None else value
