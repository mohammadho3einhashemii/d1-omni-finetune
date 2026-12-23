from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import AutoModel

from .config import LoraSettings, ModelConfig


@dataclass
class D1Internals:
    encode: Callable
    as_question: Callable
    qtypes: Any
    temperature_key: Callable
    tokenizer: Any
    temperatures: Any

    def base_temperature(self, question_dict: dict) -> float:
        q = self.as_question(question_dict)
        return float(self.temperatures.get(self.temperature_key(q), 1.0))


def _from_pretrained(cfg: ModelConfig):
    return AutoModel.from_pretrained(cfg.path, trust_remote_code=cfg.trust_remote_code,
                                     dtype=torch.float32, local_files_only=cfg.local_files_only)


def load_internals(cfg: ModelConfig) -> D1Internals:
    """Load the model once (on CPU) only to grab its internal helper functions and tokenizer."""
    tmp = _from_pretrained(cfg)
    g = type(tmp)._forward.__globals__
    internals = D1Internals(
        encode=g["encode"], as_question=g["as_question"], qtypes=g["QTYPES"],
        temperature_key=g["temperature_key"], tokenizer=tmp.tokenizer,
        temperatures=tmp.config.temperatures)
    del tmp
    gc.collect()
    torch.cuda.empty_cache()
    return internals


def build_model(model_cfg: ModelConfig, lora_cfg: LoraSettings, device: str):
    """Fresh base model + LoRA on every Linear layer of the encoder + fully trainable head."""
    m = _from_pretrained(model_cfg).to(device)
    enc_lin = [n for n, mod in m.named_modules()
               if isinstance(mod, nn.Linear) and n.startswith("encoder.")]
    pm = get_peft_model(m, LoraConfig(r=lora_cfg.r, lora_alpha=lora_cfg.alpha,
                                      lora_dropout=lora_cfg.dropout, target_modules=enc_lin))
    core = pm.base_model.model
    for p in core.head.parameters():
        p.requires_grad = True
    return pm, core