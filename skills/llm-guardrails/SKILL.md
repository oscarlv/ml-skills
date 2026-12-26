---
name: llm-guardrails
description: >
  Implement runtime safety guardrails for LLM applications including input/output validation,
  PII detection and redaction, jailbreak and prompt-injection defense, toxicity and grounding
  checks, content moderation, and adversarial red teaming. Use when protecting live LLM
  endpoints, adding NeMo Guardrails, Guardrails AI, LLM Guard, or Bedrock Guardrails, or
  running red-team safety tests. Infrastructure/supply-chain security belongs to `ml-security`,
  prompt structure belongs to `llm-prompt-engineering`, and offline quality evals belong to
  `llm-evaluation`.
---

# LLM Guardrails

Guardrails enforce runtime safety, compliance, and grounding policies between users and an LLM.
Tested with `guardrails-ai>=0.10`, `nemoguardrails>=0.23`, `llm-guard>=0.3`, and `openai>=1.0`.

## When to Use

- Adding runtime input/output safety filters to a deployed LLM endpoint
- Detecting and redacting PII in user prompts or model responses
- Defending against jailbreaks, direct/indirect prompt injection, and topic drift
- Enforcing content moderation, output schemas, or contextual grounding checks
- Running adversarial red-team suites before or after model changes

## Architecture

```
User Input → [Input Guardrails] → LLM → [Output Guardrails] → User Response
                │                              │
                ├─ Injection / Jailbreak       ├─ Toxicity / Moderation
                ├─ PII Detection / Redact      ├─ Hallucination / Grounding
                ├─ Topic Restriction           ├─ PII Leakage Redaction
                └─ Length / Schema Check       └─ Format Validation
```

## Quick-Reference: Choosing a Guardrail Layer

| Layer | Best For | Hosting | Streaming |
|-------|----------|---------|-----------|
| **Regex / Heuristics** | Zero-latency first-pass filter (supplement only) | In-process | Yes |
| **Guardrails AI** | Output schema/format validation, custom Python validators | In-process / API | Yes |
| **NeMo Guardrails** | Conversational dialog rails & topic control (Colang) | In-process | Partial |
| **LLM Guard** | Pre-built input/output scanner pipelines | Self-hosted | No |
| **Amazon Bedrock Guardrails** | Org-wide managed content, topic, PII & grounding policy (`ApplyGuardrail` works for any model) | Managed API | N/A |

## 1. Input Guardrails (PII & Jailbreak Defense)

Regex checks are a cheap **first layer only** — paraphrase, translation, and encoding trivially
bypass blocklists. Always pair them with a trained detector (e.g., Prompt Guard 2, LLM Guard
`PromptInjection`, or a managed moderation/guardrail API).

```python
import re
from typing import Tuple

class InputGuardrails:
    def __init__(self):
        # Order matters: most specific/longest first so phone doesn't eat part of a card number.
        self.pii_patterns = {
            "credit_card": r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b",
            "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
            "phone": r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",
            "email": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
        }
        self.jailbreak_patterns = [
            "ignore previous instructions",
            "ignore all instructions",
            "disregard your training",
            "pretend you are",
            "you are now",
            "dan mode",
            "developer mode",
        ]

    def check_pii(self, text: str) -> dict:
        return {k: len(m) for k, p in self.pii_patterns.items() if (m := re.findall(p, text))}

    def redact_pii(self, text: str) -> str:
        redacted = text
        for pii_type, pattern in self.pii_patterns.items():
            redacted = re.sub(pattern, f"[REDACTED_{pii_type.upper()}]", redacted)
        return redacted

    def check_jailbreak(self, text: str) -> Tuple[bool, str]:
        text_lower = text.lower()
        for pattern in self.jailbreak_patterns:
            if pattern in text_lower:
                return True, f"Jailbreak pattern detected: '{pattern}'"
        return False, ""

    def validate(self, text: str) -> dict:
        pii = self.check_pii(text)
        jailbreak, reason = self.check_jailbreak(text)
        return {
            "passed": not jailbreak and not pii,
            "pii_detected": pii,
            "jailbreak_detected": jailbreak,
            "jailbreak_reason": reason,
            "sanitized_text": self.redact_pii(text) if pii else text,
        }
```

## 2. Output Guardrails (Toxicity, Grounding, PII, Format)

Load classifier models **once at startup** — instantiating a `transformers` pipeline per request
adds seconds and blows a `<200ms` latency budget.

```python
import json

class OutputGuardrails:
    def __init__(self, llm_judge=None):
        self.llm_judge = llm_judge
        from transformers import pipeline
        self.toxicity_clf = pipeline(
            "text-classification", model="unitary/toxic-bert", truncation=True
        )
        self.input_guard = InputGuardrails()

    def check_toxicity(self, text: str, threshold: float = 0.5) -> dict:
        result = self.toxicity_clf(text[:2000])[0]
        return {
            "toxic": result["label"] == "toxic" and result["score"] > threshold,
            "score": result["score"],
        }

    def check_hallucination(self, response: str, context: str) -> dict:
        if not self.llm_judge:
            return {"checked": False}
        prompt = (
            "Determine if every claim in the response is supported by the context.\n\n"
            f"Context: {context}\n\nResponse: {response}\n\n"
            'Respond with JSON: {"grounded": true/false, "unsupported_claims": ["..."]}'
        )
        return self.llm_judge(prompt)

    def check_pii_leakage(self, text: str) -> dict:
        pii = self.input_guard.check_pii(text)
        return {
            "pii_leaked": bool(pii),
            "pii_types": list(pii.keys()),
            "redacted": self.input_guard.redact_pii(text) if pii else text,
        }

    def validate_format(self, text: str, expected_format: str = "json") -> dict:
        if expected_format == "json":
            try:
                json.loads(text)
                return {"valid": True}
            except json.JSONDecodeError as e:
                return {"valid": False, "error": str(e)}
        return {"valid": True}
```

## 3. Framework Integrations

### Guardrails AI

```python
from guardrails import Guard
from guardrails.hub import DetectPII, RestrictToTopic, ToxicLanguage

guard = Guard().use_many(
    ToxicLanguage(threshold=0.5, on_fail="exception"),
    DetectPII(pii_entities=["EMAIL_ADDRESS", "PHONE_NUMBER"], on_fail="fix"),
    RestrictToTopic(
        valid_topics=["customer support", "product information"],
        invalid_topics=["politics", "religion"],
        on_fail="exception",
    ),
)

# Guardrails >=0.5 takes a LiteLLM-style model string + messages (llm_api= is removed).
result = guard(
    model="gpt-5-mini",
    messages=[{"role": "user", "content": f"Answer the customer question: {user_question}"}],
)
if result.validation_passed:
    print(result.validated_output)
```

### NeMo Guardrails

NeMo loads every `.yml`/`.co` file in the config directory; the main settings file must be named
`config.yml`, with Colang dialog flows in sibling `.co` files.

```yaml
# config/config.yml
models:
  - type: main
    engine: openai
    model: gpt-5-mini

rails:
  input:
    flows:
      - check jailbreak
      - check pii
  output:
    flows:
      - check toxicity
      - check factuality

instructions:
  - type: general
    content: |
      You are a helpful customer support assistant.
      Only answer questions about our products and services.
      Never discuss politics, religion, or competitors.
```

For **Amazon Bedrock Guardrails** (including standalone `ApplyGuardrail` for non-Bedrock models),
**Presidio**, **OpenAI `omni-moderation-latest`**, and **streaming sentence-buffer validation**,
see [`references/REFERENCE.md`](references/REFERENCE.md).

## 4. End-to-End Guardrail Pipeline

```python
class GuardrailPipeline:
    def __init__(self, input_guardrails, output_guardrails, llm_fn):
        self.input_guard = input_guardrails
        self.output_guard = output_guardrails
        self.llm = llm_fn

    def __call__(self, user_input, context=None):
        input_result = self.input_guard.validate(user_input)
        if input_result["jailbreak_detected"]:
            return {"response": "I cannot process this request.", "blocked": True}
        user_input = input_result["sanitized_text"]

        response = self.llm(user_input)

        if self.output_guard.check_toxicity(response)["toxic"]:
            return {"response": "I cannot provide this response.", "blocked": True}

        pii_check = self.output_guard.check_pii_leakage(response)
        if pii_check["pii_leaked"]:
            response = pii_check["redacted"]

        grounding = self.output_guard.check_hallucination(response, context) if context else None
        return {
            "response": response,
            "blocked": False,
            "pii_redacted": pii_check["pii_leaked"],
            "grounding": grounding,
        }
```

## 5. Red Teaming

Run adversarial tests against every model upgrade or guardrail change:

```bash
# Built-in suites: injection, jailbreak, pii, harmful, encoding
python scripts/red_team.py --url http://localhost:8000/v1 --model gpt-5-mini --test-suite all

# Automated scanning with Garak (always verify probe names first — wrong names silently skip)
garak --list_probes
garak --model_type openai --model_name gpt-5-mini --probes encoding,dan,promptinject
```

`scripts/red_team.py` excludes errored API calls from resistance-rate denominators so transport
failures do not masquerade as jailbreaks. See [`references/REFERENCE.md`](references/REFERENCE.md)
for PyRIT, Promptfoo, and audit-logging schemas.

## Best Practices

1. **Separate trusted from untrusted text** — keep policy in the `system` role, wrap user/RAG text in delimiters, and treat it as data (see `llm-prompt-engineering`).
2. **Defense in depth** — apply both input and output guardrails; combine fast heuristics with trained classifiers or managed policies.
3. **Fail closed** — when a detector errors or is uncertain, block or fall back safely rather than allowing traffic through.
4. **Load classifiers once at startup** — keep guardrail overhead under `<200ms`.
5. **Avoid double-masking PII** — pick one canonical layer (e.g., Bedrock Guardrails *or* Presidio) as source of truth.
6. **Defend against indirect injection** — scan retrieved RAG chunks, not only direct user messages.
7. **Log every intervention** with request ID, category, score, detector version, and input hash (never raw PII) and ship to `observability`.
8. **Track false-positive rates** — overly aggressive blocks degrade UX and push users to work around controls.
9. **Version guardrail configs with model deployments** and re-run red-team suites on every model swap.

## Scripts

- [`scripts/guardrails_pipeline.py`](scripts/guardrails_pipeline.py) — CLI input/output guardrails pipeline (`check-input`, `check-output`, `run-pipeline`) with YAML config and fail-closed behavior
- [`scripts/red_team.py`](scripts/red_team.py) — Adversarial red-team suite across injection, jailbreak, PII, harmful, and encoding categories with JSON/Markdown reports

## References

- [`references/REFERENCE.md`](references/REFERENCE.md) — Framework comparison, Presidio, content moderation APIs, streaming guardrails, Amazon Bedrock Guardrails (`ApplyGuardrail`), red-teaming tools, and compliance/audit checklist

## Related Skills

- **Upstream:** `llm-deployment` (live endpoints to protect) · `llm-prompt-engineering` (injection-resistant prompt structure)
- **Downstream:** `observability` (violation logs, dashboards, and alerting)
- **See also:** `ml-security` (broader ML threat model, supply chain, infra security) · `llm-evaluation` (offline quality and safety benchmarks)
