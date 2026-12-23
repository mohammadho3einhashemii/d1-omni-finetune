<p align="center">
<img src="assets/banner.jpeg"
     alt="D1-Omni Fine-Tune"
     width="600">

# D1-Omni Fine-Tune

A modular, resumable pipeline for fine-tuning [D1-Omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M) on text classification and routing tasks, with tool routing as the reference example.

## Overview

D1-Omni is a decision model: instead of generating text, it picks from named options in a single forward pass. This project adapts it to your own labels with LoRA.

Dataset handling is separated from training through **adapters**. To use a new dataset, you write one small adapter and update the config.

On the tool-routing `test2` split, fine-tuning raised accuracy from **60.6% to 99.1%**.

## Features

- Pluggable, auto-discovered dataset adapters
- LoRA on the encoder, with a fully trainable decision head
- Crash-safe checkpointing and resume
- Run manifest that blocks resuming with changed data or settings
- Best-epoch selection and temperature calibration on validation data
- Accuracy, F1, NLL, ECE and confusion matrix reports
- FP32 CPU baseline for the unmodified model
- Colab notebook for running the workflow on a T4 GPU

## Architecture

The pipeline separates dataset-specific processing from the training and evaluation workflow.

```mermaid
flowchart TD
    A[Raw Dataset] --> B[Dataset Adapter]
    B --> C[Standardized Examples]
    C --> D[Tokenization and Encoding Cache]
    D --> E[D1-Omni Encoder with LoRA]
    E --> F[Trainable Decision Head]
    F --> G[Choice Logits]
    G --> H[Validation and Calibration]
    H --> I[Test Evaluation]
```    

## Model Details

| Property | Value |
|---|---|
| Base model | `LiquidAI/d1-omni-600M` |
| Parameters | 587M (including vision and audio encoders) |
| Backbone | LFM2.5-Encoder-350M |
| Modality used here | Text only |
| Question type used here | `choice` |

The model ships custom code, loaded with `trust_remote_code=True`. Review it before running.

## Dataset

The reference task uses the `routing` config of [stanley-nv/tool-routing-data](https://huggingface.co/datasets/stanley-nv/tool-routing-data). Each query is routed to one of: `wiki`, `websearch`, `weather`, `news`, `files`, `shell`, `other`.

| Split | Rows | Role |
|---|---:|---|
| `train` | 3,927 | Training |
| `validation` | 805 | Model selection and calibration |
| `test2` | 330 | Main held-out test |
| `test` | 210 | Extra test |

Records look like `{"query": ..., "label": ..., "source": ..., "style": ...}`. Only `query` and `label` are used. The data is LLM-generated, English only, and not human-verified.

## Fine-Tuning Methodology

1. An adapter converts each record to `{state, questions, gold}`.
2. Text and options are encoded once and cached.
3. LoRA is added to every linear layer of the encoder. The decision head is trained fully; other weights stay frozen.
4. Training uses AdamW with a linear schedule and warmup.
5. The epoch with the lowest validation loss is kept.
6. A temperature is fitted on validation data and applied to test predictions.

| Hyperparameter | Default |
|---|---|
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| Learning rate (LoRA / head) | 2e-4 / 1e-4 |
| Epochs | 3 |
| Batch size × accumulation | 2 × 8 |
| Weight decay / warmup | 0.01 / 5% |
| Max length | 512 tokens |
| Precision | auto (bf16 or fp16) |

## Tech Stack

Python, PyTorch, Hugging Face Transformers, PEFT, Accelerate, NumPy, scikit-learn, PyYAML, tqdmو Google Colab.

## Project Structure

```text
├── train.py               # training entry point
├── evaluate.py            # evaluate a fine-tuned run
├── evaluate_base.py       # tool-routing baseline (unmodified model)
├── requirements.txt
├── configs/
│   └── default.yaml
├── nootbooks
│   └── d1_omni_fine_tune_colab.ipynb
└── d1ft/
    ├── adapters/          # one module per dataset format
    │   ├── __init__.py
    │   ├── registry.py
    │   ├── identity.py
    │   └── tool_routing.py
    ├── checkpointing.py   # resume and run safety
    ├── classifier.py      # forward pass for choice questions
    ├── config.py
    ├── data.py            # loading and splitting
    ├── encoding.py        # tokenization and cache
    ├── metrics.py
    ├── model_loader.py    # model loading and LoRA
    ├── pipeline.py        # training and evaluation flow
    └── utils.py
```

## Getting Started

A CUDA GPU is needed for training with the default config.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch          # pick the build that matches your CUDA driver
pip install -r requirements.txt

hf download LiquidAI/d1-omni-600M --local-dir models/d1-omni-600M
hf download stanley-nv/tool-routing-data --repo-type dataset \
  --include "routing/*.jsonl" --local-dir data
```

The pipeline was developed against PyTorch 2.15.0.


## Training

```bash
python train.py --smoke    # quick check
python train.py            # full run
```

To resume an interrupted run, repeat the same command. Use a new `runtime.run_id` when data or settings change:

```bash
python train.py --set train.epochs=2 --set runtime.run_id=experiment-02
```

Outputs are written to `outputs/<run_id>/`, including the best trainable weights, `calibration.json`, `metrics.json` and `predictions.jsonl`.

### Using your own dataset

Create `d1ft/adapters/my_dataset.py`:

```python
from .registry import register_adapter


@register_adapter("my_dataset")
def my_dataset(rec: dict) -> dict:
    return {
        "state": rec["text"],
        "questions": {"route": {
            "type": "choice",
            "instructions": "Which category fits this text?",
            "options": ["a", "b", "c"],
        }},
        "gold": {"route": rec["category"]},
    }
```

Then point the config at it:

```bash
python train.py \
  --set data.adapter=my_dataset \
  --set data.train_path=data/my_train.jsonl \
  --set data.val_path=null \
  --set data.test_path=null \
  --set runtime.run_id=my-dataset-v1
```

With `null` paths, validation and test sets are split from the training file.

## Evaluation

```bash
# Unmodified base model, on CPU
python evaluate_base.py --out outputs/base_test2

# Fine-tuned run, on any labeled file matching the configured adapter
python evaluate.py --run-dir outputs/tool-routing-v1 --data data/routing/test.jsonl
```

### Results

Test set: `test2`, 330 queries.

| Metric | Base | Fine-tuned |
|---|---:|---:|
| Accuracy | 60.61% | **99.09%** |
| Macro-F1 | 0.626 | **0.990** |
| NLL (lower is better) | 1.145 | **0.045** |
| ECE (lower is better) | 0.225 | **0.014** |
| Correct predictions | 200 / 330 | **327 / 330** |

NLL and ECE use the model's original temperature for the base model and a validation-fitted temperature (1.7) for the fine-tuned model.

These scores come from synthetic data and may not carry over to real user traffic.

## Google Colab
You can run this project in Google Colab using a T4 GPU.

[Colab Notebook](notebooks/d1_omni_fine_tune_colab.ipynb)

## Inference and Usage

Use the trained model to make predictions on new queries. Run this from the project root:

```python
import torch

from d1ft.adapters.tool_routing import LABELS, tool_routing
from d1ft.checkpointing import restore_params
from d1ft.classifier import D1Classifier
from d1ft.config import load_config
from d1ft.data import to_examples
from d1ft.encoding import make_collator
from d1ft.metrics import softmax
from d1ft.model_loader import build_model, load_internals
from d1ft.utils import load_pt, read_json

run_dir = "outputs/tool-routing-v1"             # specify the trained model's version
device = "cuda" if torch.cuda.is_available() else "cpu"
cfg = load_config("configs/default.yaml")
calib = read_json(f"{run_dir}/calibration.json")
cfg.lora.r, cfg.lora.alpha, cfg.lora.dropout = (
    calib["lora"][k] for k in ("r", "alpha", "dropout"))

internals = load_internals(cfg.model)
_, core = build_model(cfg.model, cfg.lora, device)
clf = D1Classifier(core, internals.qtypes[calib["question_type"]])
restore_params(clf, load_pt(f"{run_dir}/trainable_best.pt"))
clf.eval()

# The adapter expects a label; this placeholder is never shown to the model.
record = tool_routing({"query": "will it rain in Amsterdam tomorrow?", "label": "other"})
record["_row"] = "inference"
example = to_examples([record], "route")[0]

ids, markers = internals.encode(
    internals.tokenizer, example.state, internals.as_question(example.question),
    calib["max_length"], None, False)
batch = make_collator(len(LABELS))(
    [{"input_ids": list(ids), "marker_pos": list(markers), "labels": 0}])
batch.pop("labels")

with torch.inference_mode():
    logits = clf(**{k: v.to(device) for k, v in batch.items()})["logits"]

probs = softmax(logits.cpu().numpy(), calib["temperature"])[0]
print(LABELS[probs.argmax()], float(probs.max()))
```

## Limitations

- Text input and `choice` questions only
- Single-turn routing with one label per query
- The reference data is synthetic, so scores may not reflect real traffic
- Random splitting for custom datasets is not stratified

## Future Improvements

- A command-line inference script
- Model selection by macro-F1 as an option
- Stratified splitting
- Unit tests and CI
- Evaluation on unseen tool sets

## Acknowledgements

- Model: [D1-Omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M) by Liquid AI, under the LFM Open License v1.0
- Dataset: [tool-routing-data](https://huggingface.co/datasets/stanley-nv/tool-routing-data) by Stanley, under CC BY 4.0

Model weights and data are not included in this repository.