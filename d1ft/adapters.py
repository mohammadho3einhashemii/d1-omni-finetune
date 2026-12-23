"""Adapters convert a raw dataset record into the standard format:

    {"state": str, "questions": {name: {"type": "choice", "instructions": str, "options": [...]}},
     "gold": {name: option_text_or_index}}      (+ optional "id")

Return None from an adapter to skip a record.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional

_REGISTRY: Dict[str, Callable[[dict], Optional[dict]]] = {}


def register_adapter(name: str):
    def deco(fn):
        _REGISTRY[name] = fn
        return fn
    return deco


def get_adapter(name: str) -> Callable[[dict], Optional[dict]]:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown adapter '{name}'. Registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


@register_adapter("identity")
def identity(rec: dict) -> dict:
    """Data is already in {state, questions, gold} format."""
    return rec