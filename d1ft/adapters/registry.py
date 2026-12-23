from __future__ import annotations

from typing import Callable, Dict, Optional

Adapter = Callable[[dict], Optional[dict]]

_REGISTRY: Dict[str, Adapter] = {}


def register_adapter(name: str):
    def deco(fn: Adapter) -> Adapter:
        if name in _REGISTRY:
            raise ValueError(f"Adapter '{name}' is already registered")
        _REGISTRY[name] = fn
        return fn
    return deco


def get_adapter(name: str) -> Adapter:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown adapter '{name}'. Registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]