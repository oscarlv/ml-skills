---
name: llm-fine-tuning
description: >
  Fine-tune and align LLMs using SFT, LoRA, QLoRA, DPO/RLHF, and sequence-level knowledge
  distillation, including adapter merging and managed training-job setup. Use when adapting
  a base model to a domain or task, aligning outputs with preference pairs, distilling a
  large teacher into a smaller student (including R1-style `<think>` reasoners), or debugging
  PEFT/TRL/QLoRA training runs. General dataset curation belongs to `llm-data`, and serving
  merged or quantized models belongs to `llm-deployment`.
---

# LLM Fine-Tuning

Adapt pre-trained LLMs to domain tasks, align behavior with preferences, or compress a frontier
teacher's capabilities into a small student model using sequence-level knowledge distillation.
Uses modern Hugging Face `transformers` (`>=4.56`), `peft`, and `trl` (`SFTConfig`, `DPOConfig`,
`processing_class`).

## When to Use

- Adapting an LLM to domain-specific terminology, tasks, or output formats
- Instruction-tuning a base model with SFT, LoRA, or QLoRA
- Aligning a model with preference pairs using DPO (or RLHF when required)
- Distilling a large teacher (e.g., DeepSeek-R1) into a small, self-hostable student model
- Merging LoRA adapters for deployment or debugging managed GPU training jobs (e.g., SageMaker)

## Method Selection

```
Need to customize an LLM?
├─ External knowledge changes frequently / needs citations
│  └─ Use RAG (`llm-rag`) before fine-tuning
├─ Small task adaptation (< 1K examples)
│  └─ Start with prompting / few-shot (`llm-prompt-engineering`)
├─ Behavior/style/format adaptation or domain capability (1K–100K+ examples)
│  ├─ No labeled training pairs, frontier teacher available
│  │  └─ Sequence-level distillation (§4) → QLoRA/LoRA SFT (§1)
│  ├─ Single GPU < 24 GB VRAM
│  │  └─ QLoRA (4-bit NF4 base + BF16 adapters)
│  ├─ Single GPU 24–80 GB VRAM
│  │  └─ LoRA (BF16 base + BF16 adapters)
│  └─ Multi-GPU / > 100K examples
│     └─ Full fine-tuning or LoRA + DeepSpeed/FSDP
└─ Have (prompt, chosen, rejected) preference pairs after SFT
   └─ DPO (§3)
```

| Method | Trainable Params | Memory | Data Needed | Typical Use |
|--------|-----------------|--------|-------------|-------------|
| **LoRA** | 0.1–1% | Low | SFT pairs | General domain/chat adaptation |
| **QLoRA** | 0.1–1% | Very Low (~6–10 GB for 7B) | SFT pairs | Single consumer/mid-tier GPU |
| **Full FT** | 100% | Very High | Large SFT corpus | Multi-GPU, maximum capacity |
| **DPO** | 0.1–1% (with LoRA) | Low–Moderate | `(prompt, chosen, rejected)` | Post-SFT preference alignment |
| **Sequence-Level KD** | Same as SFT/QLoRA | Low + teacher API cost | Teacher outputs (curated JSONL) | Small specialized or R1-style student |

## 1. LoRA and QLoRA Fine-Tuning (PEFT + TRL)

### LoRA with SFTTrainer

```python
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

model_name = "Qwen/Qwen3-8B"
# Use dtype= (torch_dtype= is deprecated in transformers>=4.56)
model = AutoModelForCausalLM.from_pretrained(
    model_name, dtype=torch.bfloat16, device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

lora_config = LoraConfig(
    r=16,                      # Start at 8–16; use 64 for complex reasoning/distillation
    lora_alpha=32,             # Usually 2x rank
    target_modules=[
        "q_proj", "v_proj", "k_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

training_args = SFTConfig(
    output_dir="./lora-output",
    max_length=2048,
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    bf16=True,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=100,
    save_strategy="steps",
    save_steps=100,
    report_to="mlflow",
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,
)
trainer.train()
trainer.save_model("./lora-adapter")
```

### QLoRA (4-bit Quantized Base + BF16 Adapters)

```python
from peft import get_peft_model, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    model_name, quantization_config=bnb_config, device_map="auto"
)
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, lora_config)
# 7B–8B model fine-tunes in ~6–10 GB VRAM
```

### LoRA Hyperparameter Quick Reference

| Parameter | Range | Guidance |
|-----------|-------|----------|
| `r` (rank) | 4–64+ | `8` simple tasks, `16–32` chat/instruct, `64` reasoning/distillation |
| `lora_alpha` | `2 * r` | Controls scaling; keep proportional to `r` |
| `target_modules` | All linear | Attention + MLP linear layers outperform attention-only |
| `lora_dropout` | 0.0–0.1 | `0.05` default; raise to `0.1` if overfitting small datasets |
| `learning_rate` | `1e-5` to `5e-4` | `2e-4` standard for LoRA/QLoRA; `1e-5`–`5e-5` for full FT |
| `epochs` | 1–5 | `1` for >= 50K samples; `2–3` for 5–20K; monitor val loss |

## 2. Dataset Formatting and Validation

Always apply the **base model's own chat template** so training and inference formatting match.
For upstream deduplication, PII scrubbing, and general corpus curation, use `llm-data`.

```python
def format_chat(example):
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": example["instruction"]},
        {"role": "assistant", "content": example["response"]},
    ]
    return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}

# Alternative single-turn Alpaca format
def format_alpaca(example):
    if example.get("input"):
        text = (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Input:\n{example['input']}\n\n### Response:\n{example['output']}"
        )
    else:
        text = f"### Instruction:\n{example['instruction']}\n\n### Response:\n{example['output']}"
    return {"text": text}
```

Quick pre-flight sanity checks before launching a GPU run:

```python
import numpy as np

def validate_training_data(dataset):
    issues = []
    empty = sum(1 for ex in dataset if not ex["response"].strip())
    if empty:
        issues.append(f"{empty} empty responses")
    dupes = len(dataset) - len({ex["instruction"] for ex in dataset})
    if dupes:
        issues.append(f"{dupes} duplicate instructions")
    lengths = [len(ex["response"].split()) for ex in dataset]
    if lengths and np.std(lengths) / max(np.mean(lengths), 1e-9) > 2:
        issues.append("High variance in response lengths")
    return issues
```

## 3. Preference Alignment (DPO)

Always run SFT first to establish task format and capability, then align with DPO on
`{"prompt", "chosen", "rejected"}` pairs. Prefer DPO over PPO/RLHF unless you specifically need
an online reward model — DPO avoids training a separate critic/reward model and is far more stable.

```python
from trl import DPOConfig, DPOTrainer

dpo_config = DPOConfig(
    output_dir="./dpo-output",
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=5e-7,
    beta=0.1,             # KL penalty: 0.05 aggressive, 0.5 conservative
    bf16=True,
    max_length=1024,
    max_prompt_length=512,
)

dpo_trainer = DPOTrainer(
    model=model,
    ref_model=None,       # Implicit frozen reference when using LoRA
    args=dpo_config,
    train_dataset=preference_dataset,
    processing_class=tokenizer,
    peft_config=lora_config,
)
dpo_trainer.train()
```

## 4. Knowledge Distillation (Sequence-Level KD)

Sequence-level KD transfers behavior from a large teacher to a small student purely through the
training data: generate responses with the teacher, curate them, and run standard SFT/QLoRA
(Sections 1–2) — no teacher logits or custom KL loss required. This is how the DeepSeek-R1-Distill
models were trained.

```
Select Teacher & Verify License → Generate (Bedrock Converse) → Curate & Verify
   → TRL Messages JSONL → SFT/QLoRA (§1–2) → Relative Student-vs-Teacher Eval
```

### Teacher Selection and License Check

Verify distillation terms **before** generating a single token, and record teacher ID, license, and
date checked in the dataset card:

| Teacher (Bedrock serverless) | Profile / Model ID | Distillation Allowed? |
|------------------------------|--------------------|-----------------------|
| DeepSeek-R1 (reasoning) | `us.deepseek.r1-v1:0` | Yes — MIT license explicitly permits distillation |
| Llama 3.3 / 4 (general) | `us.meta.llama3-3-70b-instruct-v1:0` | Yes with attribution ("Built with Llama") |
| Qwen 3 (open-weight) | Self-hosted / provider | Yes — Apache-2.0 |
| Claude / OpenAI / Gemini APIs | Proprietary | Check current ToS — typically restrict training competing models |

```bash
aws bedrock list-inference-profiles \
  --query "inferenceProfileSummaries[?contains(inferenceProfileId, 'deepseek')].inferenceProfileId"
```

### Teacher Generation via Bedrock Converse

```python
import time
import boto3
from botocore.config import Config

# Region from AWS_REGION/profile — never hardcode
bedrock = boto3.client("bedrock-runtime", config=Config(retries={"max_attempts": 0}))
TEACHER_ID = "us.deepseek.r1-v1:0"  # cross-region inference profile required for R1

def generate_teacher_response(prompt, max_retries=6):
    for attempt in range(max_retries):
        try:
            resp = bedrock.converse(
                modelId=TEACHER_ID,
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig={
                    "maxTokens": 8192,  # avoid mid-think truncation
                    "temperature": 0.6, # R1: 0.5–0.7 (temp 0 causes loops); plain QA: 0.2–0.3
                    "topP": 0.95,
                },
            )
            blocks = resp["output"]["message"]["content"]
            reasoning = next(
                (b["reasoningContent"]["reasoningText"]["text"] for b in blocks if "reasoningContent" in b),
                "",
            )
            answer = next((b["text"] for b in blocks if "text" in b), "")
            return {
                "reasoning": reasoning,
                "answer": answer,
                "usage": resp["usage"],
                "stop": resp["stopReason"],
            }
        except bedrock.exceptions.ThrottlingException:
            time.sleep(min(2 ** attempt, 60))
    raise RuntimeError(f"Throttled {max_retries} times — lower concurrency")
```

- Match the **exact inference prompt format** the student will see (system prompt, `\boxed{}` etc.).
- Generate **2–4 samples/prompt** for rejection sampling when ground truth exists.
- **Drop `stopReason == "max_tokens"`** — truncated reasoning chains teach unterminated rambling.
- **Checkpoint append-only JSONL** so throttling or spot interruptions never lose paid tokens.
- **Budget first**:
  `cost_per_1k = 1000 * (avg_in * price_in + avg_out * price_out) / 1e6`
  (Example: DeepSeek-R1 at ~$1.35/M in, ~$5.40/M out with 4k-token reasoning ≈ **$22 / 1k samples**;
  3× rejection sampling triples it. Verify live pricing.)

### Reasoning Mode: Keep or Strip `<think>`

| Domain | Action | Target Format |
|--------|--------|---------------|
| Math, code gen, grid puzzles, multi-step planning | **Keep `<think>`** | `<think>\n{reasoning}\n</think>\n\n{answer}` |
| Simple QA, extraction, classification, summarization | **Strip reasoning** | `{answer}` (saves 5–20× inference tokens) |
| Mixed / unsure (or student ≤ 2B params) | **Pilot 200 samples both ways** | Compare accuracy and output token cost |

When keeping reasoning, enforce one canonical delimiter format and **drop samples longer than
~90% of the student's `max_length` measured in the student's tokenizer**.

### Distillation Data Curation and Student Handoff

Run stages in order (implemented in `scripts/curate_distillation_data.py`):

1. **Format validation** — closed reasoning block (if `keep`), non-empty answer, `stopReason == "end_turn"`.
2. **Deduplication** — exact dedup on prompt, then MinHash near-dup at threshold 0.8.
3. **Decontamination** — 13-gram/MinHash overlap against *every* eval set you will report on.
4. **Correctness filtering** — prefer **verifiable reward** (exact match, unit tests) over LLM judges.
   When no ground truth exists, use a *different* model than the teacher as judge (keep ≥ 4/5) and
   hand-audit 50 decisions.
5. **Prompt-grouped split** — 95/5 split *by prompt ID* so the same prompt never appears in both train and val.

Output is TRL messages JSONL consumed directly by `SFTTrainer` / `scripts/finetune_lora.py`:

```json
{"messages": [
  {"role": "user", "content": "Solve: If 3x + 7 = 22, what is x? Put the final answer in \\boxed{}."},
  {"role": "assistant", "content": "<think>\n3x + 7 = 22, so 3x = 15, x = 5.\n</think>\n\n\\boxed{5}"}
]}
```

Training tweaks for distilled reasoning: use higher LoRA rank (`r=64` vs `r=16` for style transfer),
set `max_length` to cover p95 in the student's tokenizer, and run 1 epoch for >= 50K samples
(2–3 epochs for 5–20K).

### Evaluating Distillation Quality

Gate **relative to the teacher**, always reporting absolute numbers and an **un-tuned student baseline**:

| Gate | Threshold | Verification |
|------|-----------|--------------|
| Relative solve rate | `student >= 0.80 × teacher` | Same prompts, same verifier, both models |
| Format validity | `>= 0.98` | Closed `</think>` and extractable answer |
| Decontamination proof | `0` eval prompts with ≥ 13-gram overlap | Re-run against final training JSONL |
| No judge-only wins | Verifiable metric agrees with judge | Trust exact-match if they diverge |

Live-verified operational lessons for student eval (e.g., Qwen3-1.7B QLoRA on SageMaker):
- **Never pick epoch count from training loss** — evaluate the held-out set after epoch 1 before spending on epoch 2.
- **Split GPU generation from CPU scoring** — write `generations.jsonl` incrementally so scoring bugs never waste GPU time.
- **Use greedy decoding for the eval gate** (deterministic), unlike teacher generation (`temperature=0.6`).
- **Suppress thinking on un-tuned reasoning baselines** (`enable_thinking=False`) and confirm the chat template actually honors the flag — otherwise an un-tuned model can exhaust the token budget inside `<think>` and artificially inflate distillation lift.
- **Render eval prompts with the exact training chat template**, bound jobs with `max_train_seconds`, and launch-and-release long jobs rather than blocking an interactive session.
- **Validate scorers with negative controls** (see `llm-evaluation`).

### Distillation Anti-Patterns

- Distilling from a teacher whose license/ToS forbids derivative training
- Reporting scores without decontaminating against every eval set
- Truncating reasoning chains longer than student `max_length`
- Letting the teacher judge its own outputs (inflates fluency over correctness)
- Using `temperature=0` on R1-class reasoning teachers (causes repetition loops)

## 5. Merging Adapters & Managed Training Jobs

```python
from peft import PeftModel

base_model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base_model, "./lora-adapter")
merged_model = model.merge_and_unload()

merged_model.save_pretrained("./merged-model")
tokenizer.save_pretrained("./merged-model")

# Optional GGUF export for llama.cpp (convert first, then quantize):
# python convert_hf_to_gguf.py ./merged-model --outtype f16 --outfile model-f16.gguf
# llama-quantize model-f16.gguf model-Q4_K_M.gguf Q4_K_M
```

**Train/serve skew**: `transformers` 5.x writes `tokenizer_config.json` keys (e.g.,
`extra_special_tokens`) that older serving containers fail to parse — align the training and
serving `transformers` major versions before handoff to `llm-deployment`.

**Managed training jobs (SageMaker DLC, live-verified)**:
- **Never memorize DLC tags** — look up the current image at runtime in
  [aws/deep-learning-containers `available_images.md`](https://github.com/aws/deep-learning-containers/blob/master/available_images.md).
  Stale images surface misleading errors (e.g., `NameError: torch is not defined` inside `quantization_config.py`).
- **Use floors-only `requirements.txt`** and verify with `pip install --dry-run` locally before
  submitting (avoids silent 35-minute startup failures from pinned version conflicts):
  ```text
  transformers>=4.52
  trl>=0.17
  peft>=0.15
  accelerate>=1.6
  bitsandbytes>=0.46.1
  datasets>=3.5
  liger-kernel>=0.5.8
  ```
- **Enable `use_liger_kernel=True` in `SFTConfig`** for large-vocab, long-context QLoRA: a
  151,936-token vocab at 14,336 length needs ~8 GB just for fp32 cross-entropy logits and OOMs a
  24 GB A10G at step 0. Liger's fused linear cross-entropy avoids materializing the full tensor.

## Best Practices

1. **Start with QLoRA + small rank (`r=8`–`16`)**, validate on held-out eval, then scale rank or data.
2. **Prioritize data quality over quantity** — 1K clean, verified examples beat 10K noisy ones.
3. **Match the chat template identically** across data prep, training, and evaluation.
4. **Always run SFT before DPO**, and prefer DPO over full PPO/RLHF unless online rewards are required.
5. **For distillation: license check and cost estimate before token 1**, checkpoint generation, and drop `max_tokens`-truncated outputs.
6. **Use verifiable rewards over LLM judges** whenever exact answers or unit tests exist; never let the teacher judge itself.
7. **Gate distilled students relatively (`>= 0.80× teacher`)** and always baseline the un-tuned student.
8. **Use floors-only dependencies and Liger kernel** for long-context, large-vocab QLoRA on managed GPUs.
9. **Verify `transformers` compatibility** between training output and the `llm-deployment` serving container.
10. **Track runs and register merged checkpoints/adapters** via `ml-cicd` / `model-training` conventions.

## Scripts

- [`scripts/finetune_lora.py`](scripts/finetune_lora.py) — LoRA/QLoRA fine-tuning pipeline using `SFTConfig` / `SFTTrainer`
- [`scripts/prepare_dataset.py`](scripts/prepare_dataset.py) — Format conversion (Alpaca/ShareGPT/Chat), validation, length analysis, dedup, and splitting
- [`scripts/generate_teacher_data.py`](scripts/generate_teacher_data.py) — Resume-safe batch teacher generation via Bedrock Converse with retry/backoff and cost estimation
- [`scripts/curate_distillation_data.py`](scripts/curate_distillation_data.py) — Distillation curation pipeline (format check, MinHash dedup, 13-gram decontamination, exact-match/LLM-judge verify, student-tokenizer length filter, prompt-grouped TRL JSONL export)

## References

- [`references/REFERENCE.md`](references/REFERENCE.md) — Method comparisons (LoRA/QLoRA/DoRA/Full), hardware memory tables, DPO vs RLHF, format specs, troubleshooting
- [`references/distillation.md`](references/distillation.md) — Distillation types, teacher licensing matrix, Bedrock access patterns, sampling/cost math, relative quality gates

## Related Skills

- **Upstream:** `llm-data` (general dataset curation, dedup, PII scrubbing) · `llm-rag` (when retrieval should precede or complement fine-tuning)
- **Downstream:** `llm-evaluation` (checkpoint/student evaluation and negative controls) · `llm-deployment` (serving merged or quantized models)
- **See also:** `cost-optimization` (GPU sizing; distillation as a frontier-cost lever) · `ml-cicd` (model registry and promotion) · `model-training` (general distributed training patterns)
