from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import List

import torch
from tqdm import tqdm

from .data import Example
from .model_loader import D1Internals
from .utils import atomic_write


# This function generates an identifier for a particular dataset and encoding configuration.
def _cache_key(examples: List[Example], max_length: int, salt: str) -> str:
    h = hashlib.sha256(json.dumps([salt, max_length]).encode())
    for e in examples:
        h.update(json.dumps([e.uid, e.state, e.question], sort_keys=True, ensure_ascii=False).encode())
    return h.hexdigest()[:20]

# Its responsibility is to convert raw data into a numerical representation that can be processed by the D1 Omni model.
def encode_examples(examples: List[Example], internals: D1Internals, max_length: int,
                    cache_dir, salt: str):
    cache_path = Path(cache_dir) / f"encoded_{_cache_key(examples, max_length, salt)}.pkl"
    if cache_path.exists():
        try:
            with open(cache_path, "rb") as f:
                d = pickle.load(f)  # our own cache file
            if len(d["ids"]) == len(examples):
                return d["ids"], d["markers"]
        except Exception as e:  # corrupted cache -> rebuild
            print(f"[encode] cache unreadable ({e}); rebuilding")

    ids, markers = [], []
    for ex in tqdm(examples, desc="encoding", leave=False):
        q = internals.as_question(ex.question)
        i, m = internals.encode(internals.tokenizer, ex.state, q, max_length, None, False)
        m = [int(x) for x in m]
        if len(m) != len(ex.options):
            raise ValueError(
                f"encode() returned {len(m)} marker positions but the question has "
                f"{len(ex.options)} options ({ex.uid}). The 'choice' marker layout differs from the "
                f"assumption; adapt encoding.py / classifier.py.")
        ids.append(list(map(int, i)))
        markers.append(m)
    atomic_write(cache_path, lambda f: pickle.dump({"ids": ids, "markers": markers}, f))
    return ids, markers


class EncodedDataset(torch.utils.data.Dataset):
    def __init__(self, examples: List[Example], ids, markers):
        assert len(examples) == len(ids) == len(markers)
        self.examples, self.ids, self.markers = list(examples), ids, markers

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "marker_pos": self.markers[i],
                "labels": self.examples[i].label}

    def subset(self, indices) -> "EncodedDataset":
        indices = list(indices)
        return EncodedDataset([self.examples[i] for i in indices],
                              [self.ids[i] for i in indices],
                              [self.markers[i] for i in indices])

# This function is the high-level interface for creating an encoded PyTorch dataset.
def build_dataset(examples, internals, max_length, cache_dir, salt, name="") -> EncodedDataset:
    ids, markers = encode_examples(examples, internals, max_length, cache_dir, salt)
    longest = max(len(i) for i in ids)
    at_limit = sum(len(i) >= max_length for i in ids)
    print(f"[data] {name}: n={len(ids)} | max len={longest} | at max_length: {at_limit}")
    return EncodedDataset(examples, ids, markers)


def make_collator(max_options: int):
    """Pads input ids and markers; marker_mask marks real options. Width is always max_options."""
    def collator(batch):
        B = len(batch)
        L = max(len(b["input_ids"]) for b in batch)
        ids = torch.zeros(B, L, dtype=torch.long)
        mpos = torch.zeros(B, max_options, dtype=torch.long)
        mmask = torch.zeros(B, max_options, dtype=torch.bool)
        for k, b in enumerate(batch):
            ids[k, :len(b["input_ids"])] = torch.tensor(b["input_ids"])
            n = len(b["marker_pos"])
            mpos[k, :n] = torch.tensor(b["marker_pos"])
            mmask[k, :n] = True
        return {
            "input_ids": ids,
            "lengths": torch.tensor([len(b["input_ids"]) for b in batch]),
            "marker_pos": mpos,
            "marker_mask": mmask,
            "labels": torch.tensor([b["labels"] for b in batch]),
        }
    return collator