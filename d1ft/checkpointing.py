"""Crash-safe resume: manifest + signature, compact (trainable-only) checkpoints with a commit
marker, best-epoch snapshot, and a Trainer subclass wiring it all into HF's native checkpointing."""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import math
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from transformers import Trainer, TrainerCallback

from .utils import atomic_write, load_pt, read_json, save_json, save_pt, sha256_file

FINAL_FILES = ["metrics.json", "predictions.jsonl", "calibration.json",
               "trainable_best.pt", "training_done.pt"]


@dataclass
class RunContext:
    run_dir: Path
    signature: str
    keep_checkpoints: int
    use_fp16: bool

    def file(self, name: str) -> Path:
        return self.run_dir / name

    @property
    def checkpoint_dir(self) -> Path:
        return self.run_dir / "checkpoints"

    @property
    def checkpoint_files(self) -> List[str]:
        names = ["trainable_current.pt", "best_snapshot.pt", "optimizer.pt", "scheduler.pt",
                 "rng_state.pth", "trainer_state.json"]
        if self.use_fp16:                      # GradScaler state exists only for fp16
            names.append("scaler.pt")
        return names


# ----------------------------------------------------------------------------- manifest
# This section is responsible for experiment consistency. It prevents accidentally resuming training with a different model, dataset, or configuration.
def model_inventory(model_path) -> list:
    root = Path(model_path)
    # size only (no mtime), so copying/moving the model folder does not invalidate a run
    return [[str(p.relative_to(root)), p.stat().st_size] for p in sorted(root.rglob("*")) if p.is_file()]

# It records everything that should remain consistent between the original training session and a resumed training session.
def build_manifest(cfg, precision: str, data_files: List[str], n_examples: dict) -> dict:
    manifest = {
        "schema": 2,
        "cfg": cfg.manifest_view(),
        "precision": precision,
        "n_examples": n_examples,
        "model_inventory": model_inventory(cfg.model.path),
        "data_sha256": {Path(p).name: sha256_file(p) for p in data_files},
        "versions": {p: md.version(p) for p in
                     ("transformers", "torch", "peft", "accelerate", "numpy", "scikit-learn")},
    }
    return json.loads(json.dumps(manifest))   # normalise (tuples -> lists) to compare with the saved file

# This function initializes a new experiment or validates an existing one.
def init_run(run_dir: Path, manifest: dict, keep_checkpoints: int, use_fp16: bool) -> RunContext:
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.exists():
        previous = read_json(manifest_path)
        if previous != manifest:
            changed = [k for k in manifest if previous.get(k) != manifest[k]]
            if "versions" in changed:
                print("Original package versions:", previous.get("versions"))
                print("Current package versions: ", manifest["versions"])
            raise RuntimeError(f"Run configuration mismatch: {changed}. "
                               f"Restore the original settings/versions or choose a new runtime.run_id.")
    else:
        if any(run_dir.iterdir()):
            raise RuntimeError("Run directory has files but no manifest; choose a new runtime.run_id.")
        save_json(manifest, manifest_path)
    signature = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    print(f"Run directory: {run_dir} | signature: {signature[:12]}")
    return RunContext(run_dir, signature, keep_checkpoints, use_fp16)


# ----------------------------------------------------------------------------- helpers

# The first function records the size of every supplied file.
# The second function checks that those files
def file_sizes(paths) -> dict:
    return {Path(p).name: Path(p).stat().st_size for p in paths}


def sizes_match(directory: Path, sizes: dict) -> bool:
    return bool(sizes) and all((directory / n).is_file() and s > 0 and (directory / n).stat().st_size == s
                               for n, s in sizes.items())


# mark_run_complete() creates a final completion marker containing the experiment signature and output file sizes.
# run_complete() reads that marker and verifies whether the experiment was completed successfully.
def run_complete(ctx: RunContext) -> bool:
    marker = ctx.file("done.json")
    if not marker.exists():
        return False
    try:
        m = read_json(marker)
        return (m["signature"] == ctx.signature and set(m["files"]) == set(FINAL_FILES)
                and sizes_match(ctx.run_dir, m["files"]))
    except (OSError, ValueError, KeyError, TypeError):
        return False

def mark_run_complete(ctx: RunContext) -> None:
    files = file_sizes([ctx.file(n) for n in FINAL_FILES])
    save_json({"signature": ctx.signature, "files": files}, ctx.file("done.json"))


# This function saves only:
# - Trainable parameters (requires_grad=True).
# - Persistent model buffers.
# It also creates independent copies of these tensors and moves them to CPU memory.
def compact_state(model) -> dict:
    # Frozen base parameters are rebuilt from model.path, not duplicated on disk.
    # Persistent buffers are included in case the model modifies them during training.
    params = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    keys = model.state_dict().keys()
    buffers = {n: b.detach().cpu().clone() for n, b in model.named_buffers() if n in keys}
    return {"params": params, "buffers": buffers}

# This function copies saved tensors into an existing model while ensuring that they are compatible.
def _copy_into(target: dict, source: dict) -> None:
    if set(target) != set(source):
        raise RuntimeError("Checkpoint parameter/buffer names do not match the model.")
    for n, v in source.items():
        if target[n].shape != v.shape or target[n].dtype != v.dtype:
            raise RuntimeError(f"Checkpoint tensor mismatch: {n}")
        target[n].copy_(v.to(target[n].device))


# restore_compact() restores both trainable parameters and persistent buffers from a saved compact checkpoint.
def restore_compact(model, payload) -> None:
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    keys = model.state_dict().keys()
    buffers = {n: b for n, b in model.named_buffers() if n in keys}
    with torch.no_grad():
        _copy_into(params, payload["params"])
        _copy_into(buffers, payload["buffers"])


# restore_params() restores only the trainable parameters.
def restore_params(model, params: dict) -> None:
    """Load only trainable parameters (format of trainable_best.pt)."""
    target = {n: p for n, p in model.named_parameters() if p.requires_grad}
    with torch.no_grad():
        _copy_into(target, params)


# ----------------------------------------------------------------------------- callback
# This class is a custom Hugging Face Trainer callback that keeps track of the best-performing model during training.
class BestSnapshot(TrainerCallback):
    """Keeps the best-validation-loss weights in memory, and exports them into every checkpoint."""

    def __init__(self):
        self.best, self.state, self.best_epoch = float("inf"), None, None
        self.last_eval_step = -1

    # It retrieves the validation loss and compares it with the lowest validation loss observed so far.
    def on_evaluate(self, args, state, control, metrics=None, model=None, **kw):
        vl = float(metrics["eval_loss"])
        self.last_eval_step = int(state.global_step)
        if math.isfinite(vl) and vl < self.best:
            self.best, self.best_epoch = vl, float(state.epoch)
            self.state = compact_state(model)

    # These two functions allow the best-model tracking information to be saved and restored.
    def export(self) -> dict:
        return {"best": self.best, "best_epoch": self.best_epoch,
                "state": self.state, "last_eval_step": self.last_eval_step}

    def restore(self, saved: dict) -> None:
        self.best, self.best_epoch = saved["best"], saved["best_epoch"]
        self.state, self.last_eval_step = saved["state"], saved["last_eval_step"]

    # These methods control when checkpoints should be saved around epoch boundaries.
    def on_step_end(self, args, state, control, **kw):
        # If the periodic save lands on an epoch boundary, defer to on_epoch_end
        # so the checkpoint contains that epoch's validation result as well.
        if (state.global_step >= state.max_steps or
                math.isclose(state.epoch, round(state.epoch), abs_tol=1e-9)):
            control.should_save = False
        return control

    def on_epoch_end(self, args, state, control, **kw):
        control.should_save = True
        return control


# ----------------------------------------------------------------------------- checkpoints
# This function searches the experiment's checkpoint directory and identifies all valid checkpoints.
def checkpoint_candidates(ctx: RunContext) -> List[Path]:
    root = ctx.checkpoint_dir
    if not root.exists():
        return []
    required = set(ctx.checkpoint_files)
    good = []
    for cp in root.iterdir():
        match = re.fullmatch(r"checkpoint-(\d+)", cp.name)
        if not cp.is_dir() or not match:
            continue
        try:
            meta = read_json(cp / "committed.json")
            st = read_json(cp / "trainer_state.json")
            step = int(match.group(1))
            if (meta["signature"] != ctx.signature or meta["step"] != step or
                    st["global_step"] != step or not required.issubset(meta["files"]) or
                    not sizes_match(cp, meta["files"])):
                raise ValueError("Incomplete or mismatched checkpoint")
            good.append((step, cp))
        except (OSError, ValueError, KeyError, TypeError):
            print("Ignoring incomplete checkpoint:", cp.name)
    return [cp for _, cp in sorted(good, reverse=True)]


class ResumeTrainer(Trainer):
    """Uses HF's native optimizer/scheduler/scaler/RNG/TrainerState checkpoint logic.
    Overrides only model-weight serialization and adds a commit marker written LAST."""

    def __init__(self, *args, snapshot: BestSnapshot, ctx: RunContext, **kwargs):
        self.snapshot, self.ctx = snapshot, ctx
        super().__init__(*args, **kwargs)

    # This method overrides Hugging Face's default model-saving behavior.
    def _save(self, output_dir=None, state_dict=None):
        out = Path(output_dir or self.args.output_dir)
        model = self.accelerator.unwrap_model(self.model)
        save_pt(compact_state(model), out / "trainable_current.pt")

    # This method restores the model when training resumes.
    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        model = self.model if model is None else model
        cp = Path(resume_from_checkpoint)
        restore_compact(model, load_pt(cp / "trainable_current.pt"))
        self.snapshot.restore(load_pt(cp / "best_snapshot.pt"))


    # This is the central checkpoint management function.
    # It combines native Hugging Face checkpointing with additional safety mechanisms.
    def _save_checkpoint(self, model, trial):
        out = Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
        if out.exists():
            if out in checkpoint_candidates(self.ctx):
                raise RuntimeError(f"Refusing to overwrite committed checkpoint: {out}")
            shutil.rmtree(out)
        super()._save_checkpoint(model, trial)
        save_pt(self.snapshot.export(), out / "best_snapshot.pt")
        files = file_sizes([out / n for n in self.ctx.checkpoint_files])
        if not sizes_match(out, files):
            raise RuntimeError("Checkpoint files missing/empty")
        # Commit marker LAST: a partially saved directory is never resumed.
        save_json({"signature": self.ctx.signature, "step": self.state.global_step, "files": files},
                  out / "committed.json")
        # Delete older checkpoints only AFTER the new one is safely committed.
        for old in checkpoint_candidates(self.ctx)[self.ctx.keep_checkpoints:]:
            shutil.rmtree(old, ignore_errors=True)
        print(f"committed checkpoint-{self.state.global_step}")


# ---------------------------------------training_done-------------------------------------- 
def save_training_done(ctx: RunContext, snap: BestSnapshot, step: int, max_steps: int) -> None:
    if step != max_steps or snap.last_eval_step != step or snap.state is None:
        raise RuntimeError("Training or final epoch validation not completed; refusing to mark done.")
    save_pt({"signature": ctx.signature, "global_step": step, "max_steps": max_steps,
             "snapshot": snap.export()}, ctx.file("training_done.pt"))


def read_training_done(ctx: RunContext) -> Optional[dict]:
    path = ctx.file("training_done.pt")
    if not path.exists():
        return None
    result = load_pt(path)
    snap = result["snapshot"]
    if (result["signature"] != ctx.signature or result["global_step"] != result["max_steps"] or
            snap["state"] is None or snap["last_eval_step"] != result["global_step"]):
        raise RuntimeError(f"Invalid training completion file: {path}")
    return result


def final_checkpoint_to_done(ctx: RunContext, cp: Optional[Path]) -> Optional[dict]:
    """Handles interruption after the final checkpoint but before training_done.pt was written."""
    if cp is None:
        return None
    st = read_json(cp / "trainer_state.json")
    if st["global_step"] != st["max_steps"]:
        return None
    snap = BestSnapshot()
    snap.restore(load_pt(cp / "best_snapshot.pt"))
    save_training_done(ctx, snap, st["global_step"], st["max_steps"])
    return read_training_done(ctx)


def resolve_resume_state(ctx: RunContext):
    """Returns (done, last_checkpoint): done != None means training already finished."""
    done = read_training_done(ctx)
    last = None
    if done is None:
        cands = checkpoint_candidates(ctx)
        last = cands[0] if cands else None
        done = final_checkpoint_to_done(ctx, last)
    if done is None:   # stale evaluation logits cannot be reused if training is not committed
        for n in ("val_logits.npy", "test_logits.npy"):
            ctx.file(n).unlink(missing_ok=True)
    return done, last


def predict_cached(trainer, ds, path: Path, logits_fn) -> np.ndarray:
    if path.exists():
        try:
            d = np.load(path, allow_pickle=False)
            if d.ndim == 2 and d.shape[0] == len(ds) and np.isfinite(d).all():
                print("Reusing predictions:", path.name)
                return d
        except (OSError, ValueError, EOFError):
            pass
    d = logits_fn(trainer.predict(ds))
    if d.ndim != 2 or d.shape[0] != len(ds) or not np.isfinite(d).all():
        raise RuntimeError(f"Invalid prediction logits: {path}")
    atomic_write(path, lambda f: np.save(f, d, allow_pickle=False))
    return d