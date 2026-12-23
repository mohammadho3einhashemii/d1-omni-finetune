from __future__ import annotations

import importlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from .adapters import get_adapter
from .config import DataConfig


# standard example structure
@dataclass(frozen=True)
class Example:
    uid: str
    state: str
    question_name: str
    question: dict            # passed as-is to the model's as_question()
    options: Tuple[str, ...]
    label: int                # index into options


def read_jsonl(path) -> List[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{ln}: invalid JSON ({e})") from e
    return records

def _option_name(o) -> str:
    if isinstance(o, str):
        return o
    if isinstance(o, dict):
        for k in ("name", "id", "label", "value"):
            if k in o:
                return str(o[k])
    raise ValueError(f"Option must be a string or a dict with a 'name' key, got: {o!r}")


#This function converts the ground-truth answer (gold) into a numerical class index.
def _resolve_label(gold, names: Tuple[str, ...]) -> int:
    if isinstance(gold, int) and not isinstance(gold, bool):
        if not 0 <= gold < len(names):
            raise ValueError(f"gold index {gold} out of range for {len(names)} options")
        return gold
    if isinstance(gold, str):
        if gold not in names:
            raise ValueError(f"gold '{gold}' is not one of the options {list(names)}")
        return names.index(gold)
    raise ValueError(f"gold must be an option text or index, got: {gold!r}")


# Converting raw records into standrad format examples
def to_examples(records: List[dict], question_key: Optional[str]) -> List[Example]:
    examples = []
    for rec in records:
        for key in ("state", "questions", "gold"):
            if key not in rec:
                raise ValueError(f"Record {rec.get('_row')} is missing '{key}'")
        questions, gold = rec["questions"], rec["gold"]
        if not isinstance(questions, dict):
            raise ValueError(f"Record {rec['_row']}: 'questions' must be a dict name -> question")
        for qname, q in questions.items():
            if question_key and qname != question_key:
                continue
            if q.get("type") != "choice":
                raise ValueError(f"Record {rec['_row']}, question '{qname}': only type 'choice' is supported")
            raw_options = q.get("options")
            if not raw_options or len(raw_options) < 2:
                raise ValueError(f"Record {rec['_row']}, question '{qname}': need >= 2 options")
            names = tuple(_option_name(o) for o in raw_options)
            if len(set(names)) != len(names):
                raise ValueError(f"Record {rec['_row']}, question '{qname}': duplicate options")
            if isinstance(gold, dict):
                if qname not in gold:
                    raise ValueError(f"Record {rec['_row']}: no gold for question '{qname}'")
                g = gold[qname]
            elif len(questions) == 1:
                g = gold
            else:
                raise ValueError(f"Record {rec['_row']}: 'gold' must be a dict when there are several questions")

                        # Convert options to D1-Omni's native criteria format
            criteria = q.get("criteria")

            if criteria is None:
                criteria = {
                    name: (
                        option.get("description")
                        if isinstance(option, dict) else None
                    )
                    for name, option in zip(names, raw_options)
                }

            elif (
                not isinstance(criteria, dict)
                or tuple(criteria.keys()) != names
            ):
                raise ValueError(
                    f"Record {rec['_row']}, question '{qname}': "
                    "criteria keys/order must match options"
                )

            model_question = {
                "type": q["type"],
                "instructions": q["instructions"],
                "criteria": criteria,
            }
            
            examples.append(Example(
            uid=f"{rec.get('id', rec['_row'])}:{qname}",
            state=str(rec["state"]),
            question_name=qname,
            question=model_question,
            options=names,
            label=_resolve_label(g, names)))
    if not examples:
        raise ValueError("No examples were produced (check question_key / dataset content).")
    return examples


def _setup_adapter(cfg: DataConfig) -> Callable:
    if cfg.adapter_module:
        importlib.import_module(cfg.adapter_module)
    return get_adapter(cfg.adapter)


def _load_records(path, adapter, tag: str) -> List[dict]:
    out = []
    for i, rec in enumerate(read_jsonl(path)):
        rec = adapter(rec)
        if rec is None:
            continue
        rec = dict(rec)
        rec["_row"] = f"{tag}{i}"
        out.append(rec)
    return out


def split_records(records: List[dict], fraction: float, seed: int) -> Tuple[List[dict], List[dict]]:
    """Record-level split (all questions of one record stay together). Returns (rest, held_out)."""
    idx = list(range(len(records)))
    random.Random(seed).shuffle(idx)
    n = min(max(1, int(round(len(idx) * fraction))), len(idx) - 1)
    return [records[i] for i in idx[n:]], [records[i] for i in idx[:n]]


# This is the main data preparation function that combines the previous functions into a complete pipeline.
def prepare_splits(cfg: DataConfig) -> Tuple[List[Example], List[Example], List[Example]]:
    adapter = _setup_adapter(cfg)
    train_recs = _load_records(cfg.train_path, adapter, "train")

    if cfg.test_path:
        test_recs = _load_records(cfg.test_path, adapter, "test")
    else:
        train_recs, test_recs = split_records(train_recs, cfg.test_fraction, cfg.split_seed)

    if cfg.val_path:
        val_recs = _load_records(cfg.val_path, adapter, "val")
    else:
        train_recs, val_recs = split_records(train_recs, cfg.val_fraction, cfg.split_seed + 1)

    return (to_examples(train_recs, cfg.question_key),
            to_examples(val_recs, cfg.question_key),
            to_examples(test_recs, cfg.question_key))


# This function loads and prepares an individual dataset without dividing it into subsets.
# It is particularly useful when evaluating an already trained model on a new dataset.
def load_examples(path, cfg: DataConfig, tag: str = "eval") -> List[Example]:
    adapter = _setup_adapter(cfg)
    return to_examples(_load_records(path, adapter, tag), cfg.question_key)


def infer_label_space(examples: List[Example]) -> Tuple[List[str], int]:
    """Most common option list (used as class names in reports) and the max number of options."""
    counts = Counter(ex.options for ex in examples)
    if len(counts) > 1:
        print(f"[data] WARNING: {len(counts)} different option lists found; per-class metrics "
              f"are computed by option position and named after the most common list.")
    names, _ = counts.most_common(1)[0]
    return list(names), max(len(o) for o in counts)