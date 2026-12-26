---
name: cost-optimization
description: >
  Optimize and estimate costs across both ML infrastructure and LLM APIs. Covers GPU selection and pricing
  (T4 through H200), spot/preemptible fault-tolerant training, cost-oriented compression trade-offs, batch vs
  real-time serving economics, LLM model routing, provider prompt caching ROI, semantic caching, prompt
  compression economics, Batch APIs, and FinOps budgeting. Use when estimating or reducing ML training/inference
  or LLM API spend, selecting GPUs or model tiers for a budget, or designing cost-aware ML/LLM architectures.
  For live token/spend telemetry use `observability`; for prompt authoring use `llm-prompt-engineering`; for
  training-loop mechanics use `model-training`; for serving stack deployment use `model-serving`.
---

# Cost Optimization

Actionable strategies for measuring, estimating, and reducing spend across self-hosted ML compute and managed LLM APIs—without sacrificing quality or SLOs.

## When to Use

- Choosing a GPU, instance type, or LLM model tier for a target budget and latency SLO
- Estimating monthly training, serving, or LLM API costs before committing to an architecture
- Reducing GPU-hours during training (mixed precision, spot instances, early stopping, accumulation)
- Lowering inference spend (quantization, pruning, ONNX Runtime, dynamic batching, scale-to-zero)
- Cutting LLM API bills (prompt caching, model routing, semantic caching, prompt compression, Batch API)
- Establishing FinOps tagging, budget alerts, and cost-per-prediction / cost-per-feature tracking

## 1. Cost Optimization Levers at a Glance

| Domain | Lever | Typical Savings | Effort | Key Tradeoff |
|--------|-------|----------------|--------|--------------|
| **ML Compute** | Spot / preemptible instances | 60–90% | Low–Medium | Needs checkpointing + interruption handling |
| **ML Compute** | Mixed precision (BF16/FP16) | ~40% GPU-hr | Low | FP16 needs `GradScaler` (V100/T4) |
| **ML Serving** | Quantization (INT8/INT4) | 2–8× memory/cost | Low–Medium | Minor accuracy drop; verify on eval set |
| **ML Serving** | Dynamic / offline batching | 2–5× utilization | Low | Higher tail latency (100 ms–hours) |
| **ML Serving** | Scale-to-zero + warm pool | 40–80% idle | Low | 30–120 s cold start for large models |
| **ML Architecture** | Knowledge distillation | 5–20× serving | High | Offline teacher/student training cost |
| **LLM API** | Provider prompt caching | 90% on cached prefix reads | Very low | Prefix must be byte-identical |
| **LLM API** | Model routing | 40–70% | Low–Medium | Classifier/heuristic misroute risk |
| **LLM API** | Semantic / exact caching | 30–60% | Medium | Embedding lookup cost + staleness |
| **LLM API** | Batch API (24h window) | 50% | Low | Async only; re-join via `custom_id` |
| **LLM API** | Prompt compression | 20–40% | Low | Do not rewrite cached prefixes |
| **LLM API** | Fine-tuned small model | Up to 80% | High | Requires curated data + hosting ops |

## 2. ML Infrastructure Cost Breakdown

Compute dominates (60–80% of total ML spend), followed by storage (raw data, checkpoints, 5–15 GB container images), data transfer (cross-region GPU moves, egress), and platform/tooling fees (managed ML platforms, tracking, monitoring).

## 3. GPU Selection and Sizing

Always evaluate **cost-efficiency** (`samples/sec ÷ $/hr`) and **time-to-result cost** (`hours × $/GPU-hr × GPUs`), not sticker price alone.

FP16 TFLOPS below are **dense** Tensor-Core figures (vendor slides often cite 2× sparse figures requiring 2:4 sparsity). On-demand rates are AWS `us-east-1` per GPU (instance price / GPU count).

| GPU | VRAM | FP16 TFLOPS (dense) | FP16 TFLOPS (sparse) | AWS On-Demand $/GPU-hr | Best For |
|-----|------|---------------------|----------------------|------------------------|----------|
| T4 | 16 GB | 65 | 130 | $0.53 (`g4dn.xlarge`) | Inference, small training |
| V100 16GB | 16 GB | 125 | n/a | $3.06 (`p3.2xlarge`) | Legacy training |
| V100 32GB | 32 GB | 125 | n/a | $3.90 (`p3dn.24xlarge`/8) | Large-batch legacy training |
| A10G | 24 GB | 62.5 | 125 | $1.01 (`g5.xlarge`) | Inference, fine-tuning |
| L4 | 24 GB | 121 | 242 | $0.81 (`g6.xlarge`) | Cost-effective inference |
| L40S | 48 GB | 366 | 733 | $1.86 (`g6e.xlarge`) | Mid-size training (no NVLink) |
| A100 40GB | 40 GB | 312 | 624 | $4.10 (`p4d.24xlarge`/8) | Large model training |
| A100 80GB | 80 GB | 312 | 624 | $5.12 (`p4de.24xlarge`/8) | Very large models |
| H100 80GB SXM | 80 GB | 494 | 989 | $12.29 (`p5.48xlarge`/8) | LLM training, large scale |
| H200 141GB SXM | 141 GB | 494 | 989 | ~$11 (`p5e`/`p5en`/8) | Memory-bound LLM workloads |

- **Model-size heuristics**: `<500M` → T4/L4; `500M–5B` → L40S or A100 40GB (train), A10G/L4 or quantized T4 (serve); `>5B` → A100 80GB/H100/H200 (train), A100 or quantized A10G/L40S (serve). Price newer parts (B200/GB200, MI300X) directly with providers.
- **Spot reality check**: AWS spot often runs ~$0.16 (T4), ~$0.92 (V100), $1.30–1.80 (A100), $6+ (H100); A100/H100 spot capacity is frequently scarce on hyperscalers. Sub-$3 H100 rates come from neoclouds (Lambda, CoreWeave, RunPod). Accelerator-only quotes (e.g., GCP T4 ~$0.35/hr) exclude the host VM, roughly doubling effective cost.

## 4. Spot / Preemptible Training Resilience

Best for HPO sweeps, long training with checkpointing, batch inference, and ETL. Avoid for real-time endpoints or jobs under 30 minutes.

- **AWS bare EC2 does not send `SIGTERM`.** Poll IMDSv2 (`http://169.254.169.254/latest/meta-data/spot/instance-action`) every 5s (~2 min notice). `SIGTERM` *is* delivered on ECS, EKS (Node Termination Handler), and SageMaker Managed Spot (which also syncs checkpoints to S3).
- **GCP** delivers `SIGTERM` via shutdown script (~30s notice). **Azure** exposes Scheduled Events (`169.254.169.254/metadata/scheduledevents`, ~30s notice).

```python
import os, signal, sys, threading, time, urllib.request

class SpotInstanceCheckpointer:
    """Register live state via track_state() so signal handlers take no extra args."""
    def __init__(self, checkpoint_dir, interval_minutes=15):
        self.checkpoint_dir = checkpoint_dir
        self.interval = interval_minutes * 60
        self.last_save = 0.0
        self._state = None
        os.makedirs(checkpoint_dir, exist_ok=True)
        signal.signal(signal.SIGTERM, self._handle_termination)
        signal.signal(signal.SIGINT, self._handle_termination)

    def track_state(self, model, optimizer, epoch, step, loss):
        self._state = dict(model=model, optimizer=optimizer, epoch=epoch, step=step, loss=float(loss))

    def _handle_termination(self, signum, frame):
        if self._state is not None:
            self.save_checkpoint(emergency=True, **self._state)
        sys.exit(0)

    def save_checkpoint(self, model, optimizer, epoch, step, loss, emergency=False):
        import torch
        ckpt = {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch, "step": step, "loss": loss, "emergency": emergency}
        torch.save(ckpt, os.path.join(self.checkpoint_dir, f"checkpoint_e{epoch}_s{step}.pt"))
        torch.save(ckpt, os.path.join(self.checkpoint_dir, "checkpoint_latest.pt"))
        self.last_save = time.time()

    def should_checkpoint(self):
        return (time.time() - self.last_save) >= self.interval

def watch_ec2_spot_interruption(checkpointer, poll_seconds=5):
    def _token():
        req = urllib.request.Request(
            "http://169.254.169.254/latest/api/token", method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "21600"},
        )
        return urllib.request.urlopen(req, timeout=2).read().decode()

    def _loop():
        while True:
            try:
                req = urllib.request.Request(
                    "http://169.254.169.254/latest/meta-data/spot/instance-action",
                    headers={"X-aws-ec2-metadata-token": _token()},
                )
                urllib.request.urlopen(req, timeout=2).read()
                checkpointer._handle_termination("spot-interruption", None)
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    raise
            except Exception:
                pass
            time.sleep(poll_seconds)

    threading.Thread(target=_loop, daemon=True).start()
```

## 5. Training Compute Optimization

- **Mixed precision**: Use `torch.amp` (`torch.cuda.amp` is deprecated since PyTorch 2.4). Prefer `torch.bfloat16` on A100/H100 (no loss scaling needed); use `torch.float16` + `GradScaler` on V100/T4.
- **Gradient accumulation**: Reduces *activation* memory only—weights, gradients, and optimizer state stay full-size on every device (a 13B model in mixed precision still needs ~156 GB state). Trading 4 GPUs for 4× accumulation on 1 GPU is ~4× slower, not 10–20%. If *state* exceeds VRAM, use FSDP/ZeRO-3 or offload (see `model-training`).
- **Progressive resizing & early stopping**: Start CV training at lower resolution (30–50% savings) and stop runs early on validation plateaus (20–40% savings).

```python
import torch
from torch.amp import autocast, GradScaler

use_bf16 = True  # BF16 on A100/H100 (no GradScaler needed); set False for FP16 on T4/V100
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
scaler = GradScaler("cuda", enabled=not use_bf16)
accum_steps = 8
for i, batch in enumerate(dataloader):
    with autocast("cuda", dtype=amp_dtype):
        loss = criterion(model(batch["x"]), batch["y"]) / accum_steps
    scaler.scale(loss).backward()
    if (i + 1) % accum_steps == 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
```

## 6. Model Compression and Self-Hosted Serving Efficiency

- **Quantization** (`torch.ao.quantization`, not legacy `torch.quantization`):
  - Dynamic quantization (`quantize_dynamic`) for quick CPU wins without calibration data.
  - Graph-mode FX (`quantize_fx`) or PT2 export (`quantize_pt2e` with `torch.export`) for static quantization; QAT when accuracy is tight.
- **Pruning** (`torch.nn.utils.prune`):
  - Remember **masking is not compression**: `prune.*` adds `weight_orig` + mask, increasing checkpoint size until `prune.remove()`, and dense zeros yield no speedup without rebuilding narrower layers (structured) or 2:4 sparse TensorRT runtimes (unstructured).
  - Iterative pruning requires **cumulative** `amount` each step (not per-step), otherwise already-zeroed weights are re-selected and sparsity plateaus.
- **Knowledge distillation**: Standard soft/hard KL + CE loss for compact student models (for teacher→student LLM sequence distillation, see `llm-fine-tuning`).
- **ONNX Runtime**: Export with `opset_version=17` and `ORT_ENABLE_ALL` for 1.5–3× CPU/cross-platform speedup.
- **Batching & scaling**: Batch inference reaches 80–100% GPU utilization vs 10–40% for real-time endpoints. Use dynamic batching when >1s latency is acceptable, keep a warm pool of 1 replica during business hours, and scale to zero off-hours (Cloud Run L4, Azure Container Apps serverless GPU, AWS Lambda for CPU ≤10 GB).

```python
import torch.ao.quantization as tq
import onnxruntime as ort

# Dynamic INT8 quantization (CPU)
q_model = tq.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)

# ONNX Runtime with full graph optimization
opts = ort.SessionOptions()
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
session = ort.InferenceSession("model.onnx", opts)
```

## 7. LLM API Cost Optimization

Pricing below is USD per 1M tokens (verified 2026-07; re-check provider pages before budgeting). Cache reads are **0.1× input** and Batch APIs are **50% off** on both Anthropic and OpenAI.

| Model | Input $/1M | Output $/1M | Speed | Quality Tier |
|-------|-----------|------------|-------|--------------|
| `claude-fable-5` | $10.00 | $50.00 | Medium | Frontier |
| `claude-opus-5` | $5.00 | $25.00 | Medium | Excellent (reasoning) |
| `claude-sonnet-5` | $3.00 | $15.00 | Fast | Excellent (general) |
| `claude-haiku-4-5` | $1.00 | $5.00 | Very fast | Good (high volume) |
| `gpt-5` (legacy, EOL 2026-12-11) | $1.25 | $10.00 | Fast | Very good |
| `gpt-5-mini` | $0.25 | $2.00 | Very fast | Good |
| `gpt-4.1-mini` | $0.40 | $1.60 | Very fast | Good |
| Llama 4 Scout (Bedrock) | ~$0.80 | ~$2.40 | Fast | Good |
| Llama 4 / Qwen3 (self-hosted) | infra only | infra only | Varies | Good |

*(Claude 3.x is retired—do not build against it; `claude-sonnet-4-6` has no date suffix.)*

### 7.1 Provider Prompt Caching (Start Here)

Highest return per line of code. Prefix matching requires **byte-identical** tokens before the breakpoint: place stable system instructions, tool schemas, reference docs, and few-shot examples first, and variable user input last. An Anthropic cache write costs 1.25× input and reads cost 0.1×, so a prefix pays off after 2 reuses.

```python
response = client.messages.create(
    model="claude-sonnet-5",
    system=[{
        "type": "text",
        "text": long_stable_instructions,
        "cache_control": {"type": "ephemeral"},
    }],
    messages=[{"role": "user", "content": variable_user_turn}],
    max_tokens=1024,
)
print(response.usage.cache_creation_input_tokens, response.usage.cache_read_input_tokens)
```

### 7.2 Model Routing & Semantic Caching

Route simple tasks (extract/classify/summarize/translate) to small models and check specific reasoning markers *first* so the reasoning tier stays reachable. Layer exact-hash caching ($0 hit) or semantic caching (one embedding call per lookup—cheap, not free) in front of the router, and trim retrieved context to a token budget before calling the model.

```python
class ModelRouter:
    MODELS = {
        "reasoning": "claude-opus-5",
        "complex": "claude-sonnet-5",
        "simple": "gpt-5-mini",
    }
    REASONING_MARKERS = ("prove", "derive", "step by step", "step-by-step", "root cause", "plan a migration")

    def route(self, query: str) -> str:
        q = query.lower()
        if any(m in q for m in self.REASONING_MARKERS):
            return self.MODELS["reasoning"]
        if any(w in q for w in ("summarize", "extract", "classify", "translate")):
            return self.MODELS["simple"]
        if any(w in q for w in ("analyze", "reason", "compare", "evaluate")) or len(q.split()) >= 20:
            return self.MODELS["complex"]
        return self.MODELS["simple"]
```

### 7.3 Prompt Compression & Batch API

- **Prompt compression**: Strip filler/whitespace and keep only top-ranked RAG chunks within a token budget. **Never rewrite a cached prefix**—compress only the variable tail, or you pay full write cost instead of 0.1× reads.
- **Batch API (50% discount, 24h window)**: Submit JSONL requests with a unique `custom_id` on every line. Output lines arrive in arbitrary order—never match positionally.

```python
import json
from openai import OpenAI

def submit_batch(requests, model="gpt-5-mini", path="batch_input.jsonl"):
    with open(path, "w") as f:
        for i, req in enumerate(requests):
            f.write(json.dumps({
                "custom_id": f"req-{i}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {"model": model, "messages": req["messages"]},
            }) + "\n")
    client = OpenAI()
    with open(path, "rb") as fh:
        uploaded = client.files.create(file=fh, purpose="batch")
    return client.batches.create(
        input_file_id=uploaded.id, endpoint="/v1/chat/completions", completion_window="24h"
    ).id
```

## Best Practices

1. **Turn on prompt caching before anything else**—keep cached prefixes byte-stable (no timestamps, request IDs, or compression ahead of breakpoints).
2. **Right-size by cost-efficiency**, not sticker price; benchmark throughput per dollar on your actual workload.
3. **Use spot + checkpointing** for HPO, long training, and batch jobs; poll IMDS on bare EC2.
4. **Enable mixed precision (`torch.amp`) and early stopping** on every GPU training run.
5. **Route ~80% of LLM traffic** to small adequate models and cap `max_tokens` tightly.
6. **Use Batch APIs** for all non-interactive LLM workloads and offline batching for high-throughput ML inference.
7. **Quantize before scaling out**; validate accuracy and benchmark latency in-process after compression.
8. **Track cost per prediction / cost per feature** with resource tags and automated budget alerts.
9. **Evaluate fine-tuned small models** when a single narrow LLM prompt runs at high volume.

## Scripts

- `scripts/cost_analyzer.py` — GPU cost comparison, spot savings calculation, and experiment cost projection.
- `scripts/cost_estimator.py` — Monthly cost sizing for training, inference (hours or traffic + latency), and LLM API workloads.
- `scripts/model_compress.py` — Quantization (dynamic, static, QAT), pruning (unstructured, structured, iterative), and benchmarking. CLI loads built-in `--arch` demos (`mlp`/`cnn`/`transformer_block`); import functions directly for custom models and benchmark quantized models in-process with `compare_models()`.
- `scripts/cost_optimizer.py` — LLM cost optimization pipeline (routing, budgets, token accounting).
- `scripts/cache_manager.py` — Exact-hash and semantic caching manager for LLM responses.

## References

- [references/REFERENCE.md](references/REFERENCE.md) — Per-cloud GPU pricing, VRAM sizing by model size, compression tables, TCO/spot formulas, FinOps maturity model, 70+-item cost checklist, storage/data optimization, right-sizing, shared schedulers (K8s/Slurm), and monthly workload benchmarks.
- [references/llm-cost-reference.md](references/llm-cost-reference.md) — LLM pricing comparisons, semantic caching adapters, LLMLingua/context pruning, routing cascades, Batch API walkthroughs, and LLM FinOps middleware.

## Related Skills

- **`model-training`** — Mixed precision, distributed training, and GPU memory levers in training loops.
- **`model-serving`** — Dynamic batching, auto-scaling, and right-sizing production ML endpoints.
- **`llm-deployment`** — Self-hosted LLM quantization and serving throughput optimization (vLLM/SGLang/llama.cpp).
- **`llm-fine-tuning`** — Distilling or fine-tuning small specialized models to replace expensive frontier API calls.
- **`llm-prompt-engineering`** — Prefix stability, prompt structure, and context budgeting.
- **`model-monitoring`** / **`observability`** — Utilization, token usage, latency, and spend telemetry driving right-sizing.
