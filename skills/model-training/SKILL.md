---
name: model-training
description: >
  Design and run reproducible ML model training pipelines with PyTorch, TensorFlow, scikit-learn, XGBoost,
  LightGBM, and HuggingFace Trainer. Covers config-driven training, mixed precision (torch.amp), learning rate
  schedules, early stopping, Optuna/Ray Tune hyperparameter tuning, distributed training (DDP, FSDP, DeepSpeed),
  GPU memory optimization (gradient accumulation, gradient checkpointing), cross-validation, and SageMaker SDK v3
  ModelTrainer. Use when training classical or deep-learning models, tuning hyperparameters, or scaling training
  across multiple GPUs; for LLM PEFT/LoRA/QLoRA, DPO, and distillation use `llm-fine-tuning`.
---

# Model Training

Build reproducible, config-driven, GPU-efficient training pipelines across PyTorch, TensorFlow, scikit-learn, XGBoost, LightGBM, and HuggingFace `Trainer`. For LLM parameter-efficient fine-tuning (LoRA/QLoRA), RLHF/DPO, and sequence distillation, use **`llm-fine-tuning`**.

## When to Use

- Building a reproducible training loop from config files (seeds, splits, checkpoints, early stopping)
- Tuning hyperparameters with Optuna, Ray Tune, or stratified cross-validation
- Scaling training across GPUs/nodes with PyTorch DDP, FSDP, or DeepSpeed
- Optimizing training memory/throughput with `torch.amp`, gradient accumulation, or gradient checkpointing
- Launching managed training jobs on AWS SageMaker Python SDK v3 (`ModelTrainer`)

## 1. Config-Driven Training Structure

Keep every hyperparameter, path, seed, and tracking URI in YAML—never hardcode training knobs. Follow the artifact output layout expected by downstream stages (`model.joblib` + `training_report.json` with flat metric names; see `skills/ml-cicd/references/ARTIFACT_CONTRACT.md`).

```yaml
experiment: { name: "product-classifier-v2", seed: 42, tracking_uri: "http://mlflow:5000" }
data: { train_path: "data/train.parquet", val_path: "data/val.parquet", test_path: "data/test.parquet" }
model: { type: "xgboost", params: { n_estimators: 200, max_depth: 6, learning_rate: 0.05 } }
training:
  epochs: 50
  batch_size: 32
  learning_rate: 0.001
  early_stopping: { patience: 5, metric: "val_loss", mode: "min" }
  checkpoint: { save_top_k: 3, metric: "val_f1" }
```

## 2. PyTorch Training Loop (`torch.amp`)

`torch.cuda.amp` is deprecated since PyTorch 2.4—use `torch.amp`. Size `CosineAnnealingLR(T_max=...)` in `scheduler.step()` calls (`epochs` when stepping per epoch; `epochs * len(train_loader)` when stepping per batch).

```python
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler

def train_pytorch(model, train_loader, val_loader, epochs=30, lr=1e-3, patience=5, use_bf16=True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = (device.type == "cuda") and not use_bf16

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = GradScaler("cuda", enabled=use_scaler)
    criterion = nn.CrossEntropyLoss()
    best_val, stale = float("inf"), 0

    for epoch in range(epochs):
        model.train()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                loss = criterion(model(X), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                with autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    val_loss += criterion(model(X), y).item()
        val_loss /= len(val_loader)
        scheduler.step()

        if val_loss < best_val:
            best_val, stale = val_loss, 0
            torch.save(model.state_dict(), "best_model.pt")
        elif (stale := stale + 1) >= patience:
            break
    return best_val
```

## 3. Hyperparameter Tuning (Optuna)

`MedianPruner` only triggers if the objective reports intermediate steps via `trial.report(value, step)` and checks `trial.should_prune()`. Omit the pruner for single-shot `cross_val_score` objectives.

```python
import optuna
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold, cross_val_score

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 500),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "tree_method": "hist",
        "device": "cuda",
    }
    model = xgb.XGBClassifier(**params)
    return cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_weighted").mean()

study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=100, timeout=3600)
```

For LightGBM, pass `device="gpu"` (or omit for CPU).

## 4. Distributed Training (PyTorch DDP)

Launch with `torchrun --nproc_per_node=4 train.py` so `RANK`, `WORLD_SIZE`, and `LOCAL_RANK` are populated automatically:

```python
import os, torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

def train_ddp(model, dataset, batch_size=32, epochs=20, lr=1e-3):
    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    rank = dist.get_rank()

    model = DDP(model.to(local_rank), device_ids=[local_rank])
    sampler = DistributedSampler(dataset, num_replicas=dist.get_world_size(), rank=rank)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()

    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        for X, y in loader:
            X, y = X.to(local_rank), y.to(local_rank)
            opt.zero_grad(set_to_none=True)
            loss_fn(model(X), y).backward()
            opt.step()
        if rank == 0:
            torch.save(model.module.state_dict(), f"checkpoint_epoch_{epoch}.pt")
    dist.destroy_process_group()
```

Use **FSDP** or **DeepSpeed ZeRO-3** when model weights, gradients, and optimizer states exceed single-GPU VRAM (see [references/REFERENCE.md](references/REFERENCE.md)).

## 5. HuggingFace `Trainer` & GPU Memory Optimization

```python
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer

model = AutoModelForSequenceClassification.from_pretrained("answerdotai/ModernBERT-base", num_labels=2)
args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=64,
    learning_rate=2e-5,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    bf16=True,
    gradient_accumulation_steps=2,
    dataloader_num_workers=4,
    report_to="mlflow",
)
trainer = Trainer(
    model=model, args=args, train_dataset=train_ds,
    eval_dataset=val_ds, compute_metrics=compute_metrics,
)
trainer.train()
```

- **Gradient accumulation**: always flush the final partial batch: `if (i + 1) % accum == 0 or (i + 1) == len(loader): optimizer.step(); optimizer.zero_grad(set_to_none=True)`.
- **Gradient checkpointing**: call `model.gradient_checkpointing_enable()` to trade recomputation for lower activation VRAM.
- **SageMaker Python SDK v3**: v3 removed `Estimator`/`Model`/`Predictor`; launch jobs with `sagemaker.train.ModelTrainer` + `SourceCode` + `Compute` (snippet in [references/REFERENCE.md](references/REFERENCE.md)).

## 6. Learning Rate Schedules

| Schedule | Best For |
|----------|----------|
| `CosineAnnealingLR` | General deep learning & transformers |
| `Warmup + Cosine` (`SequentialLR`) | Fine-tuning pretrained backbones |
| `OneCycleLR` | Fast convergence from scratch |
| `ReduceLROnPlateau` | Adaptive decay tied to validation plateaus |
| `StepLR` | Simple fixed-epoch decay schedules |

## Best Practices

1. **Establish a simple baseline first** before deep architectures or large HPO sweeps.
2. **Drive runs from versioned config files** and seed Python, NumPy, PyTorch, and CUDA.
3. **Use `torch.amp` (`bfloat16` on A100/H100)**, `set_to_none=True`, and gradient clipping by default.
4. **Always use cross-validation** for tabular models and log flat metric names (don't trust resubstitution scores).
5. **Apply early stopping and regular checkpointing**—and only write checkpoints on `rank == 0` in DDP.
6. **Use `sampler.set_epoch(epoch)`** every epoch in DDP to avoid identical sharding across epochs.
7. **Profile data loading and GPU utilization** before scaling GPU count.
8. **Flush final partial accumulation steps** and match `T_max` to actual `scheduler.step()` frequency.

## Scripts

- `scripts/train_model.py` — Config-driven multi-framework training (`sklearn`, `xgboost`, `lightgbm`, etc.) producing `model.joblib` and `training_report.json`.
- `scripts/distributed_train.py` — PyTorch DDP multi-GPU distributed training script.

## References

- [references/REFERENCE.md](references/REFERENCE.md) — Framework & HPO comparisons (Optuna, Ray Tune), distributed strategy guide (DDP/FSDP/DeepSpeed), mixed precision guide, GPU selection, debugging checklist, early stopping/warmup schedules, and AWS SageMaker SDK v3 `ModelTrainer` example.

## Related Skills

- **`features`** — Feature engineering and point-in-time feature store retrieval feeding training.
- **`ml-pipelines`** — Orchestrating training DAGs and tracking params/metrics/artifacts (MLflow/W&B).
- **`ml-testing`** — Unit, behavioral, and quality-gate tests validating trained models.
- **`ml-cicd`** — Packaging, registry promotion, and `ARTIFACT_CONTRACT.md` conventions.
- **`cost-optimization`** — GPU sizing, spot instance checkpointing, and compression levers.
- **`model-monitoring`** — Drift and degradation triggers feeding retraining runs.
- **`llm-fine-tuning`** — LoRA/QLoRA, SFT, DPO, and distillation for LLMs.
