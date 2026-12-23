"""Adapters convert a raw dataset record into the standard format:

    {"state": str, "questions": {name: {"type": "choice", "instructions": str, "options": [...]}},
     "gold": {name: option_text_or_index}}      (+ optional "id")

Return None from an adapter to skip a record.
Every module in this package is imported automatically.
"""
from importlib import import_module
from pkgutil import iter_modules

from .registry import get_adapter, register_adapter

for _module in iter_modules(__path__):
    import_module(f"{__name__}.{_module.name}")

__all__ = ["get_adapter", "register_adapter"]