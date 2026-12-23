from __future__ import annotations

import gc
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
from transformers import Trainer, TrainingArguments

from .checkpointing import (BestSnapshot, ResumeTrainer, build_manifest, init_run, mark_run_complete,
                            predict_cached, resolve_resume_state, restore_compact, restore_params,
                            run_complete, save_training_done, read_training_done)
from .classifier import D1Classifier
from .config import Config, resolve_precision
from .data import Example, infer_label_space, load_examples, prepare_splits
from .encoding import build_dataset, make_collator
from .metrics import (build_report, compute_metrics, fit_temperature, logits_from_output, softmax)
from .model_loader import build_model, load_internals
from .utils import atomic_write, load_pt, read_json, save_json, save_pt, seed_everything


def _precision_flags(precision: str) -> dict:
    return {"bf16": precision == "bf16", "fp16": precision == "fp16"}


def _sample(items: List, n: int, seed: int) -> List:
    return random.Random(seed).sample(items, min(n, len(items)))


def _write_predictions(path: Path, examples: List[Example], probs: np.ndarray) -> None:
    def write(f):
        for ex, p in zip(examples, probs):
            k = int(p.argmax())
            row = {"uid": ex.uid, "question": ex.question_name,
                   "gold": ex.options[ex.label], "pred": ex.options[k],
                   "confidence": float(p[k]), "correct": bool(k == ex.label),
                   "probs": {o: float(p[i]) for i, o in enumerate(ex.options)}}
            f.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
    atomic_write(path, write)


def _pred_trainer(clf, cfg: Config, precision: str, tmp_dir: Path, collator) -> Trainer:
    args = TrainingArguments(
        use_cpu=(cfg.runtime.device == "cpu"),   # just for CPU
        output_dir=str(tmp_dir), per_device_eval_batch_size=cfg.runtime.eval_batch_size,
        report_to="none", remove_unused_columns=False, label_names=["labels"],
        dataloader_num_workers=cfg.runtime.num_workers, seed=cfg.train.seed,
        **_precision_flags(precision))
    return Trainer(model=clf, args=args, data_collator=collator, compute_metrics=compute_metrics)


# ============================================================================ training
def run_training(cfg: Config) -> None:
    t0 = time.time()
    device = cfg.runtime.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU visible to PyTorch.")
    precision = resolve_precision(cfg.train.precision)
    seed_everything(cfg.train.seed)
    print(f"[run] precision={precision} | device={device}")

    # ---- data
    train_ex, val_ex, test_ex = prepare_splits(cfg.data)
    if cfg.train.smoke:
        train_ex, val_ex, test_ex = _sample(train_ex, 2000, 0), _sample(val_ex, 800, 0), _sample(test_ex, 800, 0)
    label_names, max_options = infer_label_space(train_ex + val_ex + test_ex)
    print(f"[data] train={len(train_ex)} val={len(val_ex)} test={len(test_ex)} | options={label_names}")

    # ---- run directory + manifest (guards against mixing checkpoints of different setups)
    data_files = [p for p in (cfg.data.train_path, cfg.data.val_path, cfg.data.test_path) if p]
    manifest = build_manifest(cfg, precision, data_files,
                              {"train": len(train_ex), "val": len(val_ex), "test": len(test_ex)})
    ctx = init_run(cfg.run_dir, manifest, cfg.runtime.keep_checkpoints, precision == "fp16")
    if run_complete(ctx):
        print("Run already COMPLETE — nothing to do.")
        shutil.rmtree(ctx.checkpoint_dir, ignore_errors=True)
        return

    # ---- model internals + encoded datasets
    internals = load_internals(cfg.model)
    if cfg.model.question_type not in internals.qtypes:
        raise KeyError(f"question_type '{cfg.model.question_type}' not in model QTYPES: "
                       f"{list(internals.qtypes)}")
    qtype_id = internals.qtypes[cfg.model.question_type]
    print("[model] base temperature of the first question:",
          round(internals.base_temperature(train_ex[0].question), 4))

    kw = dict(internals=internals, max_length=cfg.data.max_length,
              cache_dir=cfg.paths.cache_dir, salt=cfg.model.path)
    train_ds = build_dataset(train_ex, name="train", **kw)
    val_ds = build_dataset(val_ex, name="val", **kw)
    test_ds = build_dataset(test_ex, name="test", **kw)
    small_idx = random.Random(0).sample(range(len(val_ds)), min(len(val_ds), cfg.train.val_eval_max))
    val_small_ds = val_ds.subset(small_idx)
    collator = make_collator(max_options)

    # ---- resume detection (before loading the model)
    done, last = resolve_resume_state(ctx)

    pm, core = build_model(cfg.model, cfg.lora, device)
    clf = D1Classifier(core, qtype_id)

    if done is None:
        lora_p = [p for n, p in core.named_parameters() if p.requires_grad and not n.startswith("head.")]
        head_p = list(core.head.parameters())
        print(f"LoRA params: {sum(p.numel() for p in lora_p)/1e6:.2f}M | "
              f"head params: {sum(p.numel() for p in head_p)/1e6:.2f}M")
        opt = torch.optim.AdamW([{"params": lora_p, "lr": cfg.train.lr_lora},
                                 {"params": head_p, "lr": cfg.train.lr_head}],
                                weight_decay=cfg.train.weight_decay)

        steps_per_epoch = math.ceil(len(train_ds) / (cfg.train.batch_size * cfg.train.grad_accum))
        total_steps = steps_per_epoch * cfg.train.epochs
        args = TrainingArguments(
            use_cpu=(cfg.runtime.device == "cpu"),             # just for CPU
            output_dir=str(ctx.checkpoint_dir),
            per_device_train_batch_size=cfg.train.batch_size,
            per_device_eval_batch_size=cfg.runtime.eval_batch_size,
            gradient_accumulation_steps=cfg.train.grad_accum,
            num_train_epochs=cfg.train.epochs,
            lr_scheduler_type="linear", warmup_steps=int(cfg.train.warmup_frac * total_steps),
            max_grad_norm=cfg.train.max_grad_norm,
            eval_strategy="epoch", save_strategy="steps", save_steps=cfg.runtime.save_steps,
            save_total_limit=None, save_only_model=False, load_best_model_at_end=False,
            ignore_data_skip=False, data_seed=cfg.train.seed,
            accelerator_config={"use_seedable_sampler": True},
            logging_steps=cfg.runtime.logging_steps, report_to="none",
            remove_unused_columns=False, label_names=["labels"],
            dataloader_num_workers=cfg.runtime.num_workers, seed=cfg.train.seed,
            **_precision_flags(precision))

        snap = BestSnapshot()
        trainer = ResumeTrainer(model=clf, args=args, train_dataset=train_ds, eval_dataset=val_small_ds,
                                data_collator=collator, compute_metrics=compute_metrics,
                                optimizers=(opt, None), callbacks=[snap], snapshot=snap, ctx=ctx)
        print("RESUME from " + last.name if last else "START training from scratch")
        trainer.train(resume_from_checkpoint=str(last) if last else None)
        save_training_done(ctx, snap, trainer.state.global_step, trainer.state.max_steps)
        done = read_training_done(ctx)
        # Remove Accelerate's mixed-precision forward wrapper before building a new Trainer.
        clf = trainer.accelerator.unwrap_model(clf, keep_fp32_wrapper=False)
        del trainer, opt, snap, lora_p, head_p
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print("TRAINING ALREADY DONE — evaluation only")

    # ---- best model (survives disconnection)
    snap = BestSnapshot()
    snap.restore(done["snapshot"])
    restore_compact(clf, snap.state)
    print(f"best epoch: {snap.best_epoch} | best val loss: {snap.best:.4f}")
    save_pt(snap.state["params"], ctx.file("trainable_best.pt"))

    # ---- predictions, calibration, metrics
    trainer = _pred_trainer(clf, cfg, precision, ctx.run_dir / "tmp_eval", collator)
    d_val = predict_cached(trainer, val_ds, ctx.file("val_logits.npy"), logits_from_output)
    d_test = predict_cached(trainer, test_ds, ctx.file("test_logits.npy"), logits_from_output)
    y_val = np.array([e.label for e in val_ex])
    y_test = np.array([e.label for e in test_ex])

    T = fit_temperature(d_val, y_val)
    report = build_report(d_test, y_test, label_names, T)
    report.update({"best_epoch": snap.best_epoch, "best_val_loss": snap.best,
                   "n_train": len(train_ex), "n_val": len(val_ex)})
    print(json.dumps({k: report[k] for k in ("n", "temperature", "accuracy", "macro_f1", "nll", "ece")},
                     indent=2))

    save_json(report, ctx.file("metrics.json"))
    save_json({"temperature": T, "label_names": label_names, "max_options": max_options,
               "question_type": cfg.model.question_type, "max_length": cfg.data.max_length,
               "lora": {"r": cfg.lora.r, "alpha": cfg.lora.alpha, "dropout": cfg.lora.dropout}},
              ctx.file("calibration.json"))
    _write_predictions(ctx.file("predictions.jsonl"), test_ex, softmax(d_test, T))
    mark_run_complete(ctx)
    shutil.rmtree(ctx.checkpoint_dir, ignore_errors=True)   # full optimizer checkpoints no longer needed
    shutil.rmtree(ctx.run_dir / "tmp_eval", ignore_errors=True)
    print(f"[run] done in {(time.time() - t0) / 60:.1f} min -> {ctx.run_dir}")


# ============================================================================ evaluation
def evaluate_run(cfg: Config, run_dir: str, data_path: str, out_dir: str | None = None) -> dict:
    """Evaluate a finished run (trainable_best.pt) on any JSONL file that has `gold`."""
    run_dir = Path(run_dir)
    calib = read_json(run_dir / "calibration.json")
    precision = resolve_precision(cfg.train.precision)
    device = cfg.runtime.device

    examples = load_examples(data_path, cfg.data)
    internals = load_internals(cfg.model)
    qtype_id = internals.qtypes[calib["question_type"]]
    ds = build_dataset(examples, internals, calib["max_length"], cfg.paths.cache_dir,
                       cfg.model.path, name="eval")

    cfg.lora.r, cfg.lora.alpha, cfg.lora.dropout = (calib["lora"]["r"], calib["lora"]["alpha"],
                                                    calib["lora"]["dropout"])
    pm, core = build_model(cfg.model, cfg.lora, device)
    clf = D1Classifier(core, qtype_id)
    restore_params(clf, load_pt(run_dir / "trainable_best.pt"))

    out = Path(out_dir) if out_dir else run_dir / f"eval_{Path(data_path).stem}"
    out.mkdir(parents=True, exist_ok=True)
    trainer = _pred_trainer(clf, cfg, precision, out / "tmp_eval", make_collator(calib["max_options"]))
    logits = logits_from_output(trainer.predict(ds))
    y = np.array([e.label for e in examples])

    T = calib["temperature"]
    report = build_report(logits, y, calib["label_names"], T)
    save_json(report, out / "metrics.json")
    _write_predictions(out / "predictions.jsonl", examples, softmax(logits, T))
    shutil.rmtree(out / "tmp_eval", ignore_errors=True)
    print(json.dumps({k: report[k] for k in ("n", "accuracy", "macro_f1", "nll", "ece")}, indent=2))
    print("saved to", out)
    return report