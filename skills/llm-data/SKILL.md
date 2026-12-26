---
name: llm-data
description: >
  Create, curate, annotate, deduplicate, decontaminate, and format datasets for LLM fine-tuning and alignment
  (SFT, DPO, RLHF). Covers synthetic instruction generation, on-policy preference pairs, Argilla 2.x annotation,
  MinHash LSH deduplication, benchmark decontamination, and chat-template formatting.
  Use when preparing LLM training or preference datasets; for general ETL use data-pipelines and for training loops use llm-fine-tuning.
---

# LLM Data

Training data quality is the highest-leverage factor in LLM fine-tuning and alignment. This skill
covers building, filtering, annotating, deduplicating, decontaminating, and formatting datasets
for supervised fine-tuning (SFT) and preference optimization (DPO/RLHF).

Tested with: `argilla>=2`, `datasketch>=1.6`, `datasets>=3`, `openai>=1.0`.

## When to Use

- Generating synthetic instruction-response pairs for SFT
- Building chosen/rejected preference datasets for DPO or RLHF
- Running human annotation workflows with Argilla 2.x
- Assessing data quality, removing near-duplicates, and decontaminating against eval benchmarks
- Converting between Alpaca, ShareGPT, and chat-template formats

## Pipeline Overview

```
Raw / Seed Sources → Clean & PII Scrub → Format → Annotate → Filter → Deduplicate → Decontaminate → Split & Version
```

## Format & Method Quick Reference

| Format | Schema | Best For |
|---|---|---|
| **OpenAI Chat** | `{"messages": [{"role", "content"}, ...]}` | Modern SFT (`apply_chat_template`), API fine-tuning |
| **ShareGPT** | `{"conversations": [{"from": "human"\|"gpt", "value"}]}` | Multi-turn open-source datasets |
| **Alpaca** | `{"instruction", "input", "output"}` | Single-turn legacy datasets |
| **DPO Preference** | `{"prompt", "chosen", "rejected"}` | Preference alignment (DPO, ORPO, KTO) |

| Operation | Recommended Method | Notes |
|---|---|---|
| Exact dedup | Normalized string / hash set | Fast first pass |
| Near-dup inside train | MinHash LSH (word trigrams, `threshold=0.8`) | Add fallback for texts <3 words |
| Semantic dedup | Normalized embeddings + FAISS/ANN | Avoid dense $O(N^2)$ matrix above ~25K rows |
| Benchmark decontamination | 13-gram word overlap + MinHash (`~0.8`) | Mandatory before reporting eval scores |

## 1. Synthetic Instruction Generation

`response_format={"type": "json_object"}` requires a top-level JSON **object**, so request a
wrapper key (`"pairs"`) rather than a bare array.

```python
import json
from openai import OpenAI

client = OpenAI()

def generate_instruction_data(topic: str, num_examples: int = 100, model: str = "gpt-5-mini") -> list[dict]:
    """Generate synthetic instruction-response pairs in batches."""
    examples: list[dict] = []
    system_prompt = (
        f"You are an expert data generator. Create diverse, high-quality "
        f"instruction-response pairs about {topic}. Vary difficulty, style, "
        "and task type (explain, compare, analyze, debug, create)."
    )

    for _ in range(0, num_examples, 10):
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": (
                    f"Generate 10 unique instruction-response pairs about {topic}. "
                    'Return JSON object: {"pairs": [{"instruction": "...", "response": "..."}]}'
                )},
            ],
            response_format={"type": "json_object"},
            temperature=0.9,
        )
        batch = json.loads(response.choices[0].message.content)
        examples.extend(batch.get("pairs", []))

    return examples
```

## 2. Preference Data for DPO

> [!WARNING]
> Sampling `rejected` from a *weaker* model introduces severe length and style bias: DPO learns
> "prefer verbose output from the strong model" rather than "prefer better answers." Standard
> practice is **on-policy** data — sample multiple completions from the model you are about to
> train (`temperature > 0`), then rank them with a judge or human annotators. Match length
> distributions or apply length debiasing.

```python
def generate_preference_pairs_on_policy(
    instructions: list[str],
    sample_completions,  # fn(prompt, n, temperature) -> list[str] from target model
    rank_completions,    # fn(prompt, candidates) -> (best, worst)
) -> list[dict]:
    """Build on-policy chosen/rejected pairs from the target model's own samples."""
    pairs = []
    for prompt in instructions:
        candidates = sample_completions(prompt, n=4, temperature=0.8)
        chosen, rejected = rank_completions(prompt, candidates)
        if chosen != rejected:
            pairs.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    return pairs
```

## 3. Human Annotation (Argilla 2.x)

Argilla 2.0 replaced the 1.x API (`rg.init`, `rg.FeedbackDataset`, `rg.FeedbackRecord`, and
`push_to_argilla` were removed). Use `rg.Argilla`, `rg.Dataset`, `rg.Settings`, and
`dataset.records.log`.

```python
import argilla as rg  # requires argilla >= 2.0

client = rg.Argilla(api_url="http://localhost:6900", api_key="argilla.apikey")

settings = rg.Settings(
    fields=[
        rg.TextField(name="instruction"),
        rg.TextField(name="response"),
    ],
    questions=[
        rg.RatingQuestion(name="quality", values=[1, 2, 3, 4, 5],
                          description="Rate response quality"),
        rg.TextQuestion(name="improved_response", required=False,
                        description="Provide an improved response if quality < 4"),
        rg.LabelQuestion(name="category",
                         labels=["correct", "partially_correct", "incorrect", "harmful"]),
    ],
)

dataset = rg.Dataset(name="llm-training-data", settings=settings, client=client)
dataset.create()

dataset.records.log([
    rg.Record(
        fields={"instruction": ex["instruction"], "response": ex["response"]},
        suggestions=[rg.Suggestion("quality", ex["predicted_quality"], score=0.8)],
    )
    for ex in raw_data
])

for record in dataset.records(with_responses=True):
    print(record.fields["instruction"], record.responses["quality"])
```

## 4. Quality Assessment

```python
import random
import numpy as np

def llm_quality_judge(client, instruction: str, response: str, model: str = "gpt-5-mini") -> int:
    prompt = (
        "Rate this instruction-response pair on quality (1-5) considering "
        "accuracy, helpfulness, completeness, and formatting.\n\n"
        f"Instruction: {instruction}\nResponse: {response}\n\n"
        "Return just the integer (1-5):"
    )
    result = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=5,
    )
    try:
        return int(result.choices[0].message.content.strip())
    except ValueError:
        return 3

def assess_data_quality(dataset: list[dict], client) -> dict:
    if not dataset:
        return {"error": "empty dataset"}

    inst_lens = [len(ex["instruction"].split()) for ex in dataset]
    resp_lens = [len(ex["response"].split()) for ex in dataset]
    instructions = [ex["instruction"] for ex in dataset]
    sample = random.sample(dataset, min(100, len(dataset)))
    scores = [llm_quality_judge(client, ex["instruction"], ex["response"]) for ex in sample]

    return {
        "length_stats": {
            "instruction_mean": float(np.mean(inst_lens)),
            "response_mean": float(np.mean(resp_lens)),
            "empty_responses": sum(1 for n in resp_lens if n == 0),
            "very_short_responses": sum(1 for n in resp_lens if n < 10),
        },
        "duplicates": {
            "exact_duplicates": len(instructions) - len(set(instructions)),
            "duplicate_ratio": 1.0 - len(set(instructions)) / len(instructions),
        },
        "quality_scores": {
            "mean": float(np.mean(scores)),
            "median": float(np.median(scores)),
            "below_threshold": sum(1 for s in scores if s < 3) / len(scores),
        },
    }
```

## 5. Deduplication & Decontamination

Shingle on word trigrams (not single words, which collide whenever vocabularies overlap) and
fall back to the full normalized string for texts shorter than 3 words so empty signatures do
not collapse into one false duplicate. Query before inserting in a single pass.

```python
from datasketch import MinHash, MinHashLSH

def deduplicate_dataset(dataset: list[dict], threshold: float = 0.8, num_perm: int = 128) -> list[dict]:
    """Remove near-duplicate examples using MinHash LSH."""
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    unique = []

    for i, example in enumerate(dataset):
        text = example["instruction"] + " " + example["response"]
        words = text.lower().split()
        shingles = {" ".join(words[j : j + 3]) for j in range(len(words) - 2)}
        if not shingles:
            shingles = {" ".join(words)} if words else {text.strip().lower()}

        m = MinHash(num_perm=num_perm)
        for shingle in shingles:
            m.update(shingle.encode("utf-8"))

        if lsh.query(m):  # near-duplicate already indexed
            continue
        lsh.insert(str(i), m)
        unique.append(example)

    return unique
```

Always run **benchmark decontamination** (13-gram word overlap + MinHash LSH at `~0.8`) between
your training set and every evaluation set you report on — see the `decontaminate()` helper in
[references/REFERENCE.md](references/REFERENCE.md).

## 6. Formatting for Fine-Tuning

```python
def format_for_chat(examples: list[dict], tokenizer) -> list[dict]:
    """Apply the target model's tokenizer chat template."""
    formatted = []
    for ex in examples:
        messages = []
        if ex.get("system"):
            messages.append({"role": "system", "content": ex["system"]})
        messages.append({"role": "user", "content": ex["instruction"]})
        messages.append({"role": "assistant", "content": ex["response"]})
        text = tokenizer.apply_chat_template(messages, tokenize=False)
        formatted.append({"text": text, "messages": messages})
    return formatted

def format_alpaca(examples: list[dict]) -> list[dict]:
    return [
        {"instruction": ex["instruction"], "input": ex.get("input", ""), "output": ex["response"]}
        for ex in examples
    ]
```

## Best Practices

1. **Quality over quantity** — 1K curated, diverse examples routinely beat 100K noisy ones.
2. **Decontaminate against every eval set** — skipping 13-gram / MinHash decontamination is the top cause of inflated eval scores that fail in production.
3. **Filter self-generated data** — collapse comes from recycling *unfiltered* generations; self-distillation with a verifier, judge, or human filter is effective.
4. **Use on-policy preference pairs** — avoid weak-model `rejected` responses that teach length bias.
5. **Deduplicate in layers** — exact match → MinHash LSH (trigrams) → semantic dedup on large corpora.
6. **Balance task mix and edge cases** — include refusals, "I don't know", and multi-step reasoning; avoid over-representing one topic.
7. **Scrub PII and verify licensing** — check source licenses and teacher-model ToS before training or commercial release.
8. **Version datasets and write a data card** — track exact dataset hashes/versions alongside trained model checkpoints.

## Scripts

- [scripts/generate_synthetic.py](scripts/generate_synthetic.py) — Synthetic data generation supporting self-instruct, evol-instruct, and topic-based generation with MinHash quality filtering.
- [scripts/curate_dataset.py](scripts/curate_dataset.py) — End-to-end curation CLI: MinHash deduplication, quality scoring, language detection, PII detection/removal (incl. Luhn credit card check), splitting, and stats.

## References

- [references/REFERENCE.md](references/REFERENCE.md) — Self-Instruct/Evol-Instruct/MAGPIE/UltraChat comparison, Argilla 2.x RLHF setup, semantic dedup caveats, 13-gram decontamination code, recommended data mixing ratios, format converters, and licensing checklist.

## Related Skills

- **Upstream:** `data-pipelines` (raw ingestion, extraction, and ETL before LLM curation)
- **Downstream:** `llm-fine-tuning` (SFT/DPO training on curated datasets) · `llm-rag` (cleaned corpora for chunking/indexing)
- **See also:** `ml-security` (PII scrubbing and compliance) · `llm-evaluation` (verifying decontamination and downstream quality)
