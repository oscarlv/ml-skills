---
name: observability
description: >
  Implement unified observability for both classic ML models and LLM applications in production. Covers structured
  prediction and prompt/completion logging, OpenTelemetry distributed tracing, LangSmith and Langfuse v3 tracing,
  SHAP/LIME explainability, slice-based error and fairness analysis, LLM token/cost tracking, streaming latency
  (TTFT, TPS, E2E), user feedback loops, and hallucination/quality alerting. Use when debugging model outputs,
  explaining predictions, tracing ML/LLM pipelines, auditing fairness, or monitoring LLM latency and spend.
  For statistical drift detection, Evidently/Whylogs profiling, Prometheus ML alerts, and retraining triggers,
  use `model-monitoring`; for pricing, budgeting, ROI, and cost-reduction strategies, use `cost-optimization`.
---

# ML & LLM Observability

Go beyond uptime metrics to understand **why** classic ML models and LLM applications behave the way they do — across logs, traces, explanations, cost, fairness, and quality.

Tested with: `langfuse>=3`, `langsmith>=0.4`, `arize-phoenix>=8`, `openai>=1.0`, `shap>=0.45`.

## When to Use

- Debugging unexpected ML predictions or degraded LLM outputs in production
- Adding per-prediction explainability (SHAP/LIME) for compliance or triage
- Instrumenting distributed traces across ML pipelines, RAG chains, or agents
- Tracking LLM token usage, cost attribution, TTFT/TPS latency, and rate limits
- Running slice-based performance analysis, fairness audits, and user feedback loops

## Three Pillars

| Pillar | Classic ML | LLM Applications |
|--------|------------|------------------|
| **Metrics** | Accuracy, latency, drift, fairness | TTFT, TPS, E2E latency, token cost, error/hallucination rate |
| **Logs** | Inputs, predictions, probabilities, model version | Prompts, completions (PII-redacted), token usage, feedback |
| **Traces** | Request → preprocess → inference → postprocess | Request → retrieval → tool calls → generation → guardrails |

### Key LLM Targets

| Metric | Description | Typical Target |
|--------|-------------|----------------|
| TTFT | Time to First Token | < 500 ms |
| TPS | Tokens Per Second | > 30 |
| E2E Latency | Total response time | < 3 s |
| Error Rate | API failures / total | < 1% |
| Quality Score | LLM-judge or human rating | > 4 / 5 |
| Hallucination Rate | Ungrounded claims | < 5% |

## 1. Structured Logging & LLM Cost Tracking

### Classic ML Prediction Logger

```python
import json
import logging
from datetime import datetime, timezone
from uuid import uuid4


class PredictionLogger:
    def __init__(self, log_path="predictions.jsonl"):
        self.logger = logging.getLogger("predictions")
        handler = logging.FileHandler(log_path)
        handler.setFormatter(logging.Formatter("%(message)s"))
        self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False

    def log(self, features, prediction, model_version, metadata=None):
        record = {
            "prediction_id": str(uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "features": features if isinstance(features, dict) else features.tolist(),
            "prediction": float(prediction) if not isinstance(prediction, list) else prediction,
            "metadata": metadata or {},
        }
        self.logger.info(json.dumps(record))
        return record["prediction_id"]
```

### LLM Token & Cost Tracker

Prefer authoritative `usage` blocks returned by the provider. If estimating locally: use `tiktoken.encoding_for_model(model)` (OpenAI only; modern models use `o200k_base`) or `client.messages.count_tokens(...)` for Claude.

```python
from datetime import datetime, timezone
import pandas as pd


class LLMCostTracker:
    # Per-1M-token reference pricing (re-verify against provider pricing pages; gpt-5 is legacy EOL 2026-12-11)
    PRICING = {
        "gpt-5-mini": {"input": 0.25, "output": 2.00},
        "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
        "claude-opus-5": {"input": 5.00, "output": 25.00},
        "claude-sonnet-5": {"input": 3.00, "output": 15.00},
        "claude-haiku-4-5": {"input": 1.00, "output": 5.00},
    }

    def __init__(self):
        self.records = []

    def track(self, model, input_tokens, output_tokens, metadata=None):
        if model not in self.PRICING:
            raise KeyError(f"No pricing for '{model}'; add it to PRICING")
        p = self.PRICING[model]
        cost = (input_tokens * p["input"] + output_tokens * p["output"]) / 1_000_000
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "cost_usd": round(cost, 6),
            "metadata": metadata or {},
        }
        self.records.append(record)
        return record

    def daily_report(self):
        df = pd.DataFrame(self.records)
        return df.groupby("model").agg(
            input_tokens=("input_tokens", "sum"),
            output_tokens=("output_tokens", "sum"),
            cost_usd=("cost_usd", "sum"),
            request_count=("total_tokens", "count"),
        )
```

### LLM Streaming Latency (TTFT / TPS)

```python
import time
from dataclasses import dataclass


@dataclass
class LLMLatencyMetrics:
    ttft_ms: float
    tps: float
    total_ms: float
    input_tokens: int
    output_tokens: int


def measure_streaming_latency(client, messages, model="gpt-5-mini"):
    start = time.time()
    first_token_time, chunk_count, usage = None, 0, None

    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
        stream_options={"include_usage": True},
    )
    for chunk in stream:
        if chunk.usage:
            usage = chunk.usage
        if chunk.choices and chunk.choices[0].delta.content:
            if first_token_time is None:
                first_token_time = time.time()
            chunk_count += 1

    end = time.time()
    ttft = (first_token_time - start) * 1000 if first_token_time else 0
    gen_s = (end - first_token_time) if first_token_time else 0
    output_tokens = usage.completion_tokens if usage else chunk_count
    input_tokens = usage.prompt_tokens if usage else 0
    return LLMLatencyMetrics(
        ttft_ms=round(ttft, 1),
        tps=round(output_tokens / gen_s, 1) if gen_s > 0 else 0,
        total_ms=round((end - start) * 1000, 1),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
```

## 2. Distributed Tracing

### OpenTelemetry (Classic ML Pipelines)

```python
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

provider = TracerProvider()
provider.add_span_processor(
    BatchSpanProcessor(OTLPSpanExporter(endpoint="http://jaeger:4317"))
)
trace.set_tracer_provider(provider)
tracer = trace.get_tracer("ml-service")


def predict_with_tracing(features, model, preprocessor):
    with tracer.start_as_current_span("prediction_pipeline") as span:
        span.set_attribute("model.version", "v1.0")
        span.set_attribute("input.feature_count", len(features))
        with tracer.start_as_current_span("preprocessing"):
            processed = preprocessor.transform(features)
            span.set_attribute("preprocessing.output_shape", str(processed.shape))
        with tracer.start_as_current_span("inference"):
            prediction = model.predict(processed)
            span.set_attribute("prediction.value", float(prediction[0]))
        with tracer.start_as_current_span("postprocessing"):
            return postprocess(prediction)
```

### LangSmith (LLM Tracing)

```python
import os
from langsmith import traceable

# Use LANGSMITH_* (LANGCHAIN_* vars are legacy aliases)
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_API_KEY"] = "lsv2_pt_..."
os.environ["LANGSMITH_PROJECT"] = "my-llm-app"


@traceable(run_type="llm", name="custom-llm-call")
def call_llm(client, query: str) -> str:
    resp = client.chat.completions.create(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": query}],
    )
    return resp.choices[0].message.content
```

### Langfuse v3 (OpenTelemetry-Based)

Langfuse v3 removed `langfuse.decorators` and `langfuse_context`; use top-level `observe` and `get_client()`.

```python
from langfuse import observe, get_client

langfuse = get_client()


@observe()
def my_rag_pipeline(query: str):
    with langfuse.start_as_current_span(name="retrieval") as span:
        docs = retriever.invoke(query)
        span.update(output={"n_docs": len(docs)})

    with langfuse.start_as_current_generation(
        name="generation", model="gpt-5-mini"
    ) as gen:
        response = llm.invoke(format_prompt(query, docs))
        gen.update(output=response)

    langfuse.update_current_trace(metadata={"n_docs": len(docs)})
    langfuse.score_current_trace(name="relevance", value=0.9)
    return response


langfuse.flush()  # required before short-lived processes exit
```

## 3. Explainability (Classic ML)

### SHAP (Handles `<0.45` and `>=0.45` Shapes)

```python
import numpy as np
import shap


def normalize_shap(shap_values, positive_class=1):
    """Reduce SHAP output to (n_samples, n_features) across SHAP versions."""
    sv = shap_values
    if isinstance(sv, list):
        sv = sv[positive_class] if len(sv) == 2 else sv[0]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[..., positive_class if sv.shape[-1] > positive_class else 0]
    return sv


class ModelExplainer:
    def __init__(self, model, X_train, feature_names, model_type="tree"):
        self.model = model
        self.feature_names = list(feature_names)
        if model_type == "tree":
            self.explainer = shap.TreeExplainer(model)
        elif model_type == "linear":
            self.explainer = shap.LinearExplainer(model, X_train)
        else:
            self.explainer = shap.KernelExplainer(model.predict, shap.sample(X_train, 100))

    def _base_value(self, positive_class=1):
        ev = np.asarray(self.explainer.expected_value)
        if ev.ndim == 0:
            return float(ev)
        return float(ev[positive_class] if ev.shape[0] > positive_class else ev[0])

    def explain_single(self, instance):
        x = instance.reshape(1, -1)
        sv = normalize_shap(self.explainer.shap_values(x))[0]
        contribs = list(zip(self.feature_names, [float(v) for v in sv]))
        return {
            "base_value": self._base_value(),
            "prediction": float(self.model.predict(x)[0]),
            "feature_contributions": dict(contribs),
            "top_positive": sorted(contribs, key=lambda c: c[1], reverse=True)[:5],
            "top_negative": sorted(contribs, key=lambda c: c[1])[:5],
        }

    def explain_batch(self, X):
        sv = normalize_shap(self.explainer.shap_values(X))
        importance = np.abs(sv).mean(axis=0)
        return dict(sorted(zip(self.feature_names, importance), key=lambda c: c[1], reverse=True))
```

### LIME (Local Black-Box Surrogate)

```python
from lime.lime_tabular import LimeTabularExplainer

explainer = LimeTabularExplainer(
    X_train.values, feature_names=feature_names, class_names=class_names, mode="classification"
)
exp = explainer.explain_instance(instance, model.predict_proba, num_features=10, num_samples=5000)
contributions = exp.as_list()
# exp.intercept is a dict keyed by label (not a list)
label = exp.available_labels()[0]
intercept = exp.intercept[label]
```

## 4. Slice Analysis, Fairness & Quality Feedback

### 4.1 Classic ML: Slice Analysis & Fairness Metrics

```python
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score


def slice_analysis(df, pred_col, target_col, slice_columns, min_samples=30):
    rows = []
    for col in slice_columns:
        for val in df[col].unique():
            sub = df[df[col] == val]
            if len(sub) < min_samples:
                continue
            rows.append({
                "slice_column": col,
                "slice_value": str(val),
                "sample_size": len(sub),
                "accuracy": accuracy_score(sub[target_col], sub[pred_col]),
                "f1": f1_score(sub[target_col], sub[pred_col], average="weighted"),
                "positive_rate": sub[pred_col].mean(),
            })
    res = pd.DataFrame(rows)
    res["underperforming"] = res["accuracy"] < accuracy_score(df[target_col], df[pred_col]) * 0.9
    return res


def compute_fairness_metrics(y_true, y_pred, sensitive_attr):
    metrics = {}
    for group in sensitive_attr.unique():
        mask = sensitive_attr == group
        metrics[group] = {
            "accuracy": accuracy_score(y_true[mask], y_pred[mask]),
            "positive_rate": y_pred[mask].mean(),
            "tpr": recall_score(y_true[mask], y_pred[mask], zero_division=0),
            "fpr": ((y_pred[mask] == 1) & (y_true[mask] == 0)).sum() / max((y_true[mask] == 0).sum(), 1),
            "sample_size": int(mask.sum()),
        }
    groups = [m for m in metrics.values() if isinstance(m, dict)]
    rates = [m["positive_rate"] for m in groups]
    tprs = [m["tpr"] for m in groups]
    fprs = [m["fpr"] for m in groups]
    metrics["disparate_impact"] = min(rates) / max(rates) if max(rates) > 0 else 0
    metrics["equal_opportunity_gap"] = max(tprs) - min(tprs)
    metrics["fpr_gap"] = max(fprs) - min(fprs)
    metrics["equalized_odds_gap"] = max(metrics["equal_opportunity_gap"], metrics["fpr_gap"])
    return metrics
```

### 4.2 LLM: User Feedback Loop

```python
from collections import Counter
from datetime import datetime, timezone
from statistics import mean


class FeedbackCollector:
    def __init__(self, storage):
        self.storage = storage

    def log_interaction(self, trace_id, query, response, metadata=None):
        self.storage.save({
            "trace_id": trace_id,
            "query": query,
            "response": response,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "metadata": metadata,
            "feedback": None,
        })

    def add_feedback(self, trace_id, rating, comment=None):
        rec = self.storage.get(trace_id)
        rec["feedback"] = {
            "rating": rating,
            "comment": comment,
            "feedback_at": datetime.now(timezone.utc).isoformat(),
        }
        self.storage.update(rec)

    def quality_report(self, start_date, end_date):
        records = self.storage.query(start_date=start_date, end_date=end_date)
        with_feedback = [r for r in records if r["feedback"]]
        ratings = [r["feedback"]["rating"] for r in with_feedback]
        return {
            "total_interactions": len(records),
            "feedback_rate": len(with_feedback) / max(len(records), 1),
            "avg_rating": mean(ratings) if ratings else None,
            "rating_distribution": dict(Counter(ratings)),
        }
```

## 5. LLM-Only Alerting Rules

> **Scope note:** These alerts cover LLM-specific telemetry (TTFT, daily token spend, judge quality score, rate limits). For classical ML accuracy/latency/volume alerts and Prometheus rules, use `model-monitoring`.

```yaml
# llm_alerts.yaml
alerts:
  - {name: high_error_rate, metric: llm_error_rate, condition: "> 0.05", window: 15m, severity: critical, channels: [slack, pagerduty]}
  - {name: high_ttft, metric: llm_ttft_p95, condition: "> 2000", window: 10m, severity: warning, channels: [slack]}
  - {name: cost_spike, metric: llm_daily_cost, condition: "> 500", window: 1d, severity: warning, channels: [slack, email]}
  - {name: quality_drop, metric: llm_quality_score_avg, condition: "< 3.5", window: 1h, severity: warning, channels: [slack]}
  - {name: rate_limit_near, metric: llm_rate_limit_usage, condition: "> 0.8", window: 5m, severity: warning, channels: [slack]}
```

## Best Practices

1. **Assign a unique ID to every prediction and trace** — correlate logs, ground truth, and user feedback end to end.
2. **Redact PII before logging prompts/completions** and enforce log retention policies.
3. **Pick SHAP for global + local additive attribution** (especially `TreeExplainer`); reserve LIME for local rule-style black-box explanations (never average LIME weights globally).
4. **Track TTFT separately from total latency** and count authoritative provider `usage` tokens rather than stream chunks.
5. **Fail loudly on unknown model pricing** — never silently bill unmapped models at `$0`.
6. **Slice metrics by business segment and sensitive group** alongside aggregate scores.
7. **Sample production LLM traces** for automated LLM-judge quality and hallucination audits.
8. **Instrument OpenTelemetry from day one** — retrofitting distributed tracing is expensive.

## Scripts

- `scripts/prediction_logger.py` — Structured ML prediction logging with tracing
- `scripts/explain_predictions.py` — SHAP/LIME explainability engine
- `scripts/llm_monitor.py` — LLM latency, token usage, and cost monitoring
- `scripts/quality_tracker.py` — LLM quality metrics and feedback collection

## References

- [references/REFERENCE.md](references/REFERENCE.md) — ML explainability tools, SHAP types, fairness metrics/impossibility results, logging architectures, and regulatory requirements
- [references/llm-observability.md](references/llm-observability.md) — LLM platform comparisons (LangSmith, Langfuse, Phoenix/Arize), OpenLLMetry tracing hierarchies, and multi-dimensional cost attribution

## Related Skills

- **Upstream:** `model-serving`, `model-monitoring`, `llm-deployment`, `llm-guardrails` (traces, prediction logs, violation events)
- **Downstream:** `cost-optimization` (token/spend telemetry), `llm-evaluation` (production samples for eval suites), `model-training` (root-cause fixes)
- **See also:** `ml-security` (fairness/bias compliance and PII handling)
