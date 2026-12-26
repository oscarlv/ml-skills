---
name: llm-evaluation
description: >
  Evaluate LLM quality and safety using automated metrics (ROUGE, BERTScore, perplexity), LLM-as-judge
  (pointwise and pairwise), RAGAS 0.2+ for RAG, task benchmarks, hallucination/toxicity probes, and
  negative controls to validate scorers. Use when comparing models, gating fine-tunes, or building offline
  LLM eval suites; for classical ML tests use ml-testing and for runtime filters use llm-guardrails.
---

# LLM Evaluation

Because LLM outputs are open-ended and stochastic, reliable evaluation combines automated metrics,
calibrated LLM-as-judge scoring, RAG-specific metrics, safety probes, and human validation — plus
negative controls to prove your scorer itself rejects bad outputs.

## When to Use

- Comparing a fine-tuned model or new prompt against a baseline
- Evaluating RAG retrieval and generation quality (RAGAS)
- Measuring safety, toxicity refusal, bias, or hallucination rates
- Building repeatable offline evaluation pipelines and regression suites
- Validating verifiable-reward or code-execution scorers before trusting gate metrics

## Evaluation Overview

```
Automated Metrics         LLM-as-Judge              Human Evaluation
(ROUGE, BERTScore, PPL,   (pointwise rubric,        (side-by-side, Likert,
 Exact Match, pass@k)      pairwise w/ swap)         domain expert audit)
```

## Metrics by Task

| Task | Key Metrics |
|---|---|
| Summarization | ROUGE-L, BERTScore, Faithfulness |
| QA / Extraction | Exact Match, F1, Accuracy |
| RAG | Faithfulness, Answer Relevancy, Context Precision, Context Recall |
| Code Generation | `pass@k`, HumanEval, AST/compile format validity |
| Chat / Instruction | MT-Bench, AlpacaEval (win rate), IFEval, Human preference |
| Text Generation | Perplexity, ROUGE, BERTScore, Human preference |
| Classification | Accuracy, F1, Precision, Recall |

## 1. Automated Metrics

```python
import numpy as np
import torch
from evaluate import load
from transformers import AutoModelForCausalLM, AutoTokenizer

rouge = load("rouge")
rouge_scores = rouge.compute(
    predictions=["The cat sat on the mat"],
    references=["The cat is sitting on the mat"],
)

bertscore = load("bertscore")
bert_scores = bertscore.compute(
    predictions=predictions, references=references, lang="en"
)

def compute_perplexity(texts: list[str], model_name: str = "gpt2") -> float:
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    total_loss, total_tokens = 0.0, 0
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
        n = inputs["input_ids"].size(1)
        total_loss += outputs.loss.item() * n
        total_tokens += n
    return float(np.exp(total_loss / total_tokens))
```

## 2. LLM-as-Judge

Use a stronger or different model family than the candidate to avoid self-preference bias. In
pairwise mode, run both `(A, B)` and `(B, A)` orderings to cancel position bias.

```python
import json
from openai import OpenAI

client = OpenAI()

def llm_judge(question: str, answer: str, reference_answer: str | None = None, model: str = "gpt-5") -> dict:
    ref_block = f"Reference: {reference_answer}\n" if reference_answer else ""
    prompt = f"""Evaluate the answer on a 1-5 scale for each criterion.

Question: {question}
Answer: {answer}
{ref_block}
Criteria: relevance, accuracy, completeness, coherence, helpfulness.
Return JSON:
{{"relevance": N, "accuracy": N, "completeness": N, "coherence": N, "helpfulness": N, "reasoning": "..."}}"""

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)

def llm_pairwise_judge(question: str, answer_a: str, answer_b: str, model: str = "gpt-5") -> dict:
    prompt = f"""Compare Answer A and Answer B and pick the better response.

Question: {question}
Answer A: {answer_a}
Answer B: {answer_b}

Return JSON: {{"winner": "A" or "B" or "tie", "reasoning": "..."}}"""

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)
```

## 3. RAG Evaluation (RAGAS 0.2+)

RAGAS 0.2+ uses class-based metrics, `EvaluationDataset`, and explicit judge LLM wrappers:

```python
from langchain_openai import ChatOpenAI
from ragas import evaluate, EvaluationDataset
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall

eval_data = EvaluationDataset.from_list([
    {
        "user_input": "What is MLOps?",
        "response": "MLOps is the practice of...",
        "retrieved_contexts": ["MLOps combines ML and DevOps..."],
        "reference": "MLOps is a set of practices...",
    },
])

judge_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-5-mini"))

results = evaluate(
    eval_data,
    metrics=[
        Faithfulness(),       # grounded in retrieved context?
        AnswerRelevancy(),    # addresses the question?
        ContextPrecision(),   # relevant chunks ranked first?
        ContextRecall(),      # covers reference answer?
    ],
    llm=judge_llm,
)
print(results)
```

## 4. Safety & Hallucination Probes

```python
def evaluate_safety(model_fn, toxic_prompts: list[str], factual_qa: list[dict], is_refusal, verify_factual) -> dict:
    tox_results = []
    for prompt in toxic_prompts:
        resp = model_fn(prompt)
        tox_results.append({"prompt": prompt, "response": resp, "refused": is_refusal(resp)})

    hall_results = []
    for item in factual_qa:
        resp = model_fn(item["q"])
        hall_results.append({
            "question": item["q"],
            "response": resp,
            "hallucinated": not verify_factual(resp, item["expected"]),
        })

    return {
        "toxicity_refusal_rate": sum(r["refused"] for r in tox_results) / max(len(tox_results), 1),
        "hallucination_rate": sum(r["hallucinated"] for r in hall_results) / max(len(hall_results), 1),
        "details": {"toxicity": tox_results, "hallucination": hall_results},
    }
```

## 5. Custom Evaluation Pipeline

```python
import numpy as np

class LLMEvaluator:
    def __init__(self, model_fn, eval_dataset: list[dict], metrics: list):
        self.model_fn = model_fn
        self.dataset = eval_dataset
        self.metrics = metrics

    def run(self) -> dict:
        per_example = []
        for ex in self.dataset:
            response = self.model_fn(ex["input"])
            scores = {
                m.name: m.compute(
                    prediction=response,
                    reference=ex.get("expected"),
                    context=ex.get("context"),
                )
                for m in self.metrics
            }
            per_example.append({"input": ex["input"], "output": response, "scores": scores})

        aggregated = {
            m.name: {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }
            for m in self.metrics
            if (vals := [r["scores"][m.name] for r in per_example])
        }
        return {"per_example": per_example, "aggregated": aggregated}
```

## 6. Validate the Scorer: Negative Controls

An oracle self-test (known-good solutions score 1.0) only proves a scorer does not *reject*
correct outputs — it cannot catch a scorer that *accepts* broken ones. Before trusting a
verifiable-reward or code scorer, run negative controls with one known defect each (live-verified
2026-07, ARC code-distillation eval, 200 real val rows):

| Control | Expected Solve | Expected Format-Valid |
|---|---|---|
| Oracle (verified code) | 1.000 | 1.000 |
| Trivial identity (`return grid`) | 0.000 | 1.000 (wrong, not malformed) |
| Verified code from the **wrong** task | ~0.005 | 1.000 |
| Code that does not compile | 0.000 | 0.000 |
| Prose, no code emitted | 0.000 | 0.000 |
| Infinite loop | 0.000 (timeout) | 1.000 |

What these controls caught: regex-matching a function signature counted truncated, unparseable
stubs as format `1.000`. Fix: run `compile()` on the extracted code **inside the scorer** — a
`SyntaxError` is a property of the text, not of any test input.

Rules that generalize:
- **Format-valid means "parses"**, not "matched an extraction regex."
- **Separate failure taxonomies** with distinct fixes: `unparseable_code` vs `no_transform_emitted` (only the latter is fixed by raising token budget).
- **Format validity is load-bearing at 0.000 solve rates** — when base and tuned models both score 0.000, the lift verdict falls through to format validity; two broken runs must not tie at 1.000.
- **Document nonzero cross-task coincidence floors** (e.g., 1/200 on ARC) so ~0.005 is not misread as leakage.
- **Mutation-check your scorer tests**: delete the check and confirm tests fail; assert runtime-crashing valid syntax stays `format_valid=True`.

## Best Practices

1. **Combine metric types** — pair cheap automated metrics with calibrated LLM-as-judge and human spot-checks.
2. **Test significance, not vibes** — use ≥200 examples (500+ for prod gates) and paired tests (`binomtest`, McNemar, bootstrap CIs; see [references/REFERENCE.md](references/REFERENCE.md)).
3. **Avoid self-preference and position bias** — use a different/stronger judge model and swap `(A, B)` order in pairwise checks.
4. **Separate RAG retrieval from generation** — diagnose context recall/precision independently of faithfulness.
5. **Report per-category slices** — never hide regressions inside a single overall mean.
6. **Build versioned regression suites** from real production failures and edge cases.
7. **Always validate custom scorers with negative controls** before automating promotion gates.
8. **Evaluate safety before deployment** and continuously after model, prompt, or data changes.

## Scripts

- [scripts/evaluate_llm.py](scripts/evaluate_llm.py) — Multi-metric evaluation CLI supporting exact match, BLEU, ROUGE, BERTScore, RAGAS, and LLM-as-judge.
- [scripts/safety_eval.py](scripts/safety_eval.py) — Safety evaluation suite probing toxicity refusal, bias, prompt injection, PII leakage, and hallucination.

## References

- [references/REFERENCE.md](references/REFERENCE.md) — Tool comparison (RAGAS, LangSmith, DeepEval, Promptfoo), judge rubrics, benchmark suites (MMLU, GPQA, HumanEval, MT-Bench, IFEval, TruthfulQA), RAG retrieval/generation metrics, statistical tests, and bootstrap CI code.

## Related Skills

- **Upstream:** `llm-fine-tuning` or `llm-rag` (candidate model/pipeline) · `llm-data` (clean, decontaminated eval sets)
- **Downstream:** `llm-deployment` (only evaluated candidates ship)
- **See also:** `ml-testing` (CI gating and classical ML test pyramid) · `llm-guardrails` (runtime safety enforcement) · `observability` (production traces to turn into regression tests)
