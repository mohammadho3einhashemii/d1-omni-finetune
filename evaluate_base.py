"""Evaluate local, unmodified D1-Omni in FP32 on CPU. Run from project root."""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

from d1ft.classifier import D1Classifier
from d1ft.config import DataConfig, ModelConfig
from d1ft.data import load_examples
from d1ft.encoding import build_dataset, make_collator
from d1ft.metrics import build_report, softmax
from d1ft.model_loader import D1Internals, _from_pretrained
from d1ft.utils import atomic_write, save_json, sha256_file
from d1ft.adapters.tool_routing import LABELS

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/d1-omni-600M")
    p.add_argument("--data", default="data/routing/test2.jsonl")
    p.add_argument("--out", default=None)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--cache-dir", default=".cache")
    p.add_argument("--limit", type=int, default=None, help="First N rows for a smoke test only")
    args = p.parse_args()
    if min(args.batch_size, args.threads, args.max_length) < 1 or (args.limit is not None and args.limit < 1):
        p.error("batch-size, threads, max-length and limit must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    if not Path(args.model).is_dir():
        p.error(f"Local model directory not found: {args.model}")
    out = Path(args.out or ("outputs/base_test2" if args.limit is None else f"outputs/base_test2_smoke_{args.limit}"))
    out.mkdir(parents=True, exist_ok=True)

    # Reading and preparing dataset
    cfg = DataConfig(adapter="tool_routing", question_key="route", max_length=args.max_length)
    examples = load_examples(args.data, cfg, tag="test")
    total_rows = len(examples)
    if args.limit is not None:
        examples = examples[:args.limit]
    if len({ex.uid for ex in examples}) != len(examples):
        raise ValueError("Duplicate query IDs in evaluation data; inspect the test file before comparing runs.")
    print(f"Samples: {len(examples)}/{total_rows} | labels: {dict(Counter(ex.options[ex.label] for ex in examples))}")
    if args.limit is None and total_rows != 330:
        print(f"WARNING: expected 330 rows in the original test2, found {total_rows}.")

    # Load a single model; avoid a second copy, LoRA, Trainer and optimizer.
    start = time.perf_counter()
    model = _from_pretrained(ModelConfig(path=args.model, local_files_only=True)).to("cpu").eval()
    g = type(model)._forward.__globals__
    internals = D1Internals(
        encode=g["encode"], as_question=g["as_question"], qtypes=g["QTYPES"],
        temperature_key=g["temperature_key"], tokenizer=model.tokenizer,
        temperatures=model.config.temperatures,
    )
    clf = D1Classifier(model, internals.qtypes["choice"]).eval()
    load_seconds = time.perf_counter() - start
    T = internals.base_temperature(examples[0].question)
    if not math.isfinite(T) or T <= 0:
        raise ValueError(f"Invalid base temperature: {T}")

    # Encoding and creating Batchs
    start = time.perf_counter()
    ds = build_dataset(examples, internals, args.max_length, args.cache_dir, args.model, name="base_test")
    encoding_seconds = time.perf_counter() - start
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0,
                        collate_fn=make_collator(len(LABELS)))

    # running model Inference
    chunks = []
    start = time.perf_counter()
    with torch.inference_mode():
        for batch in tqdm(loader, desc="FP32 CPU inference"):
            batch.pop("labels")  # gold is never supplied to the model
            logits = clf(**batch)["logits"]
            chunks.append(logits.cpu().numpy())
    inference_seconds = time.perf_counter() - start
    logits = np.concatenate(chunks, axis=0)

    # Logits to predictions
    if logits.shape != (len(examples), len(LABELS)) or not np.isfinite(logits).all():
        raise RuntimeError(f"Invalid logits: {logits.shape}")
    y = np.array([ex.label for ex in examples])
    probs = softmax(logits, T)

    # calculating metrices
    report = build_report(logits, y, LABELS, T)
    raw_report = build_report(logits, y, LABELS, 1.0)

    # Keep a 7x7 matrix even if a small smoke subset omits classes.
    report["confusion_matrix"]["rows_true_cols_pred"] = confusion_matrix(
        y, logits.argmax(1), labels=list(range(len(LABELS)))
    ).tolist()
    report.update({
        "model_path": args.model, "device": "cpu", "dtype": "float32",
        "data_path": args.data, "dataset_sha256": sha256_file(args.data),
        "smoke_test": args.limit is not None, "total_rows": total_rows,
        "batch_size": args.batch_size, "threads": args.threads, "max_length": args.max_length,
        "temperature_source": "original model configuration (not fitted on test)",
        "uncalibrated": {"nll": raw_report["nll"], "ece": raw_report["ece"]},
        "load_seconds": load_seconds, "encoding_seconds": encoding_seconds,
        "inference_seconds": inference_seconds,
        "mean_inference_ms_per_sample": 1000 * inference_seconds / len(examples),
        "torch_version": str(torch.__version__),
    })
    save_json(report, out / "metrics.json")
    atomic_write(out / "logits.npy", lambda f: np.save(f, logits, allow_pickle=False))

    def write_predictions(f):
        for ex, pr in zip(examples, probs):
            k = int(pr.argmax())
            row = {"uid": ex.uid, "question": ex.question_name, "query": ex.state,
                   "gold": ex.options[ex.label], "pred": ex.options[k],
                   "confidence": float(pr[k]), "correct": bool(k == ex.label),
                   "probs": {name: float(pr[i]) for i, name in enumerate(ex.options)}}
            f.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
    atomic_write(out / "predictions.jsonl", write_predictions)
    print(json.dumps({k: report[k] for k in ("n", "accuracy", "macro_f1", "weighted_f1", "nll", "ece", "inference_seconds", "mean_inference_ms_per_sample")}, indent=2))
    print(f"Saved results to {out.resolve()}")


if __name__ == "__main__":
    main()

