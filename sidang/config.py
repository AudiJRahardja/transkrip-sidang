"""Settings loader.

Order (later wins):
1. config/default.toml
2. config/local.toml (optional, git-ignored)
3. environment variables  SIDANG_<SECTION>__<KEY>=value
"""

from __future__ import annotations

import copy
import os
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FILE = ROOT / "config" / "default.toml"
LOCAL_FILE = ROOT / "config" / "local.toml"
ENV_PREFIX = "SIDANG_"


class Section(dict):
    """A dict that also allows attribute access: settings.asr.checkpoint."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:  # pragma: no cover - clearer error message
            raise AttributeError(name) from exc


class Settings(dict):
    def __getattr__(self, name: str) -> Section:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def _cast(value: str, like: Any) -> Any:
    """Convert an env-var string to the type of the default value."""
    if isinstance(like, bool):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(like, int):
        return int(value)
    if isinstance(like, float):
        return float(value)
    return value


def _merge(base: dict, extra: dict) -> dict:
    for key, val in extra.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _merge(base[key], val)
        else:
            base[key] = val
    return base


def load_settings(overrides: dict | None = None, env: dict | None = None) -> Settings:
    with open(DEFAULT_FILE, "rb") as fh:
        data = tomllib.load(fh)
    if LOCAL_FILE.exists():
        with open(LOCAL_FILE, "rb") as fh:
            _merge(data, tomllib.load(fh))

    env = os.environ if env is None else env
    for name, raw in env.items():
        if not name.startswith(ENV_PREFIX) or "__" not in name:
            continue
        section, key = name[len(ENV_PREFIX):].lower().split("__", 1)
        if section in data and key in data[section]:
            data[section][key] = _cast(raw, data[section][key])

    if overrides:
        _merge(data, copy.deepcopy(overrides))

    return Settings({k: Section(v) for k, v in data.items()})
