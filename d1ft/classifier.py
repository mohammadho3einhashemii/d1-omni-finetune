from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e9  # logit of padded (non-existent) options


class D1Classifier(nn.Module):
    """Custom forward, equivalent to the model's official _forward for text + one `choice`
    question. Output: logits [B, max_options]; padded options get a very negative logit."""

    def __init__(self, core: nn.Module, qtype_id: int):
        super().__init__()
        self.core = core
        self.qtype_id = int(qtype_id)

    def forward(self, input_ids, lengths, marker_pos, marker_mask, labels=None):
        c = self.core
        B, L = input_ids.shape
        K = marker_pos.shape[1]
        dev = input_ids.device
        pad = torch.arange(L, device=dev)[None] < lengths[:, None]

        h = c.encoder.embed_tokens(input_ids) * pad[:, :, None]
        h = c.encoder(h, pad, torch.zeros(B, dtype=torch.long, device=dev))

        qtype = torch.full((B,), self.qtype_id, dtype=torch.long, device=dev)
        logits = c.head(h, pad, marker_pos, marker_mask, qtype)[:, :K].float()
        logits = logits.masked_fill(~marker_mask, NEG)

        out = {"logits": logits}
        if labels is not None:
            out["loss"] = F.cross_entropy(logits, labels.long())
        return out