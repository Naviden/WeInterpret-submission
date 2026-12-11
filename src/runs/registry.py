"""Component resolution by name, and config loading."""

from __future__ import annotations

import os
from typing import Any

from src import config


def _split_spec(spec: Any) -> tuple[str, dict[str, Any]]:
    """Accept either ``"name"`` or ``{"name": ..., **kwargs}``."""
    if isinstance(spec, str):
        return spec, {}
    if isinstance(spec, dict):
        payload = dict(spec)
        name = payload.pop("name", None)
        if not name:
            raise ValueError(f"component spec is missing a 'name': {spec!r}")
        return name, payload
    raise TypeError(f"component spec must be a string or dict, got {type(spec)!r}")


def embedding_model(spec: Any):
    from src.embeddings import models

    name, kwargs = _split_spec(spec)
    return models.load(name, **kwargs)


def sense_strategy(spec: Any):
    from src.senses import strategies

    name, kwargs = _split_spec(spec)
    return strategies.load(name, **kwargs)


def load_config(path: str) -> dict[str, Any]:
    """Read a YAML or JSON config; relative paths resolve against `configs/`."""
    if not os.path.isabs(path):
        candidate = os.path.join(config.PROJECT_ROOT, "configs", path)
        path = candidate if os.path.exists(candidate) else path
    if not os.path.exists(path):
        raise FileNotFoundError(f"config not found: {path}")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    if path.endswith((".yaml", ".yml")):
        import yaml
        payload = yaml.safe_load(text)
    else:
        import json
        payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError(f"config must be a mapping at the top level: {path}")
    payload.setdefault("_source", os.path.relpath(path, config.PROJECT_ROOT))
    return payload
