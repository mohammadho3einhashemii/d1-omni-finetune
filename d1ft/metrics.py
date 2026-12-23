from __future__ import annotations

from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

# Extracting logits from the model output and converting them into a NumPy array.
def _logits_of(predictions) -> np.ndarray:
    lg = predictions[0] if isinstance(predictions, tuple) else predictions
    return np.asarray(lg)


# During training, we want to determine whether the model is improving or not.
def compute_metrics(ep) -> dict:
    """Used by the Trainer at the end of every epoch."""
    lg, y = _logits_of(ep.predictions), np.asarray(ep.label_ids)
    pred = lg.argmax(1)
    return {"acc": float((pred == y).mean()),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0))}


def logits_from_output(pred_out) -> np.ndarray:
    return _logits_of(pred_out.predictions)


# Converting Logits to Probabilities.
def softmax(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Calibration temperature fitted on validation (minimises cross-entropy)."""
    lg = torch.tensor(logits, dtype=torch.float32)
    yy = torch.tensor(y, dtype=torch.long)
    losses = [(F.cross_entropy(lg / T, yy).item(), float(T)) for T in np.arange(0.3, 6.01, 0.1)]
    return float(min(losses)[1])


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def build_report(logits: np.ndarray, y: np.ndarray, label_names: List[str], T: float) -> dict:
    K = logits.shape[1]
    names = list(label_names) + [f"option_{i}" for i in range(len(label_names), K)]
    probs = softmax(logits, T)
    pred = probs.argmax(1)
    labels = list(range(K))
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    nll = float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None)).mean())
    return {
        "n": int(len(y)),
        "temperature": float(T),
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, labels=labels, average="weighted", zero_division=0)),
        "nll": nll,
        "ece": expected_calibration_error(probs, y),
        "per_class": {names[i]: {"precision": float(pr[i]), "recall": float(rc[i]),
                                 "f1": float(f1[i]), "support": int(sup[i])} for i in labels},
        "confusion_matrix": {"labels": names,
                             "rows_true_cols_pred": confusion_matrix(y, pred, labels=labels).tolist()},
    }