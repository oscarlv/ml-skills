---
name: model-monitoring
description: >
  Monitor traditional/classical ML models in production and detect data, concept, and label drift. Covers
  Evidently 0.7+ reports and tests, Whylogs profiling, statistical and multivariate drift detection (PSI, KS,
  chi-squared, Wasserstein, KL/JS, MMD, domain classifier), performance monitoring, ground truth collection,
  Prometheus ML metrics, tiered alerting, and automated retraining triggers. Use when setting up production
  monitoring for non-LLM ML models, detecting distribution shifts, diagnosing metric decay, configuring
  Prometheus alerts, or triggering retraining pipelines; for distributed tracing, SHAP/LIME explainability,
  or LLM production monitoring/alerting, use `observability`.
---

# Model Monitoring & Drift Detection

Track production ML health, catch distribution shifts early, and trigger retraining before degradation impacts business outcomes.

## When to Use

- Setting up monitoring, dashboards, and alerts for newly deployed ML models
- Detecting data drift `P(X)`, concept drift `P(Y|X)`, or label drift `P(Y)`
- Investigating sudden or gradual model performance drops
- Implementing ground truth feedback loops and SLA checks
- Configuring automated retraining triggers based on drift or metric decay

## Types of Drift

| Drift Type | What Changes | Detectable Without Labels? | Example |
|------------|--------------|----------------------------|---------|
| Data drift | Input distribution `P(X)` | Yes | User age or income shifts over time |
| Concept drift | Relationship `P(Y\|X)` | No (needs ground truth or proxies) | Fraud patterns evolve |
| Label drift | Target distribution `P(Y)` | Only with ground truth | Baseline conversion rate drops |

## 1. Evidently 0.7+ Reports & Checks

Evidently 0.7+ removed `evidently.report`, `metric_preset`, and `test_suite`. Use `Report`, `Dataset`, `DataDefinition`, and `include_tests=True`.

```python
from evidently import Report, Dataset, DataDefinition
from evidently.presets import (
    DataDriftPreset,
    DataSummaryPreset,
    ClassificationPreset,
    RegressionPreset,
)

# Replaces ColumnMapping
definition = DataDefinition(
    numerical_columns=["feature_1", "feature_2"],
    categorical_columns=["segment"],
)
reference = Dataset.from_pandas(reference_df, data_definition=definition)
production = Dataset.from_pandas(production_df, data_definition=definition)

# Drift report (run() returns a snapshot)
drift_report = Report([
    DataDriftPreset(
        num_method="ks",
        cat_method="chisquare",
        num_threshold=0.05,
        cat_threshold=0.05,
    )
])
snapshot = drift_report.run(production, reference)
snapshot.save_html("drift_report.html")
drift_dict = snapshot.dict()

# Combined report with pass/fail tests (replaces TestSuite)
checked_report = Report(
    [DataDriftPreset(), ClassificationPreset(), DataSummaryPreset()],
    include_tests=True,
)
checked_snapshot = checked_report.run(production, reference)
results = checked_snapshot.dict()
```

## 2. Whylogs Profiling & Constraints

```python
import whylogs as why
from whylogs.core.constraints import ConstraintsBuilder
from whylogs.core.constraints.factories import (
    greater_than_number,
    no_missing_values,
    is_in_range,
)

result = why.log(production_df)
profile = result.profile()
result.writer("local").write(dest="profiles/")

builder = ConstraintsBuilder(dataset_profile_view=profile.view())
builder.add_constraint(no_missing_values(column_name="user_id"))
builder.add_constraint(greater_than_number(column_name="score", number=0.0))
builder.add_constraint(is_in_range(column_name="age", lower=0, upper=150))

report = builder.build().generate_constraints_report()
passed = sum(r.passed for r in report)
failed = sum(r.failed for r in report)
print(f"Passed: {passed}, Failed: {failed}")
```

## 3. Statistical & Multivariate Drift Tests

```python
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score


def calculate_psi(reference, current, n_bins=10):
    """Population Stability Index: <0.1 stable, 0.1-0.2 moderate, >0.2 significant."""
    breakpoints = np.quantile(reference, np.linspace(0, 1, n_bins + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    ref_counts = np.histogram(reference, bins=breakpoints)[0]
    cur_counts = np.histogram(current, bins=breakpoints)[0]

    ref_pct = (ref_counts + 1) / (len(reference) + n_bins)
    cur_pct = (cur_counts + 1) / (len(current) + n_bins)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def ks_drift_test(reference, current, significance=0.05):
    """Two-sample KS test for numerical features."""
    statistic, p_value = stats.ks_2samp(reference, current)
    return {
        "test": "ks",
        "statistic": statistic,
        "p_value": p_value,
        "drift_detected": p_value < significance,
    }


def chi2_drift_test(reference, current, significance=0.05):
    """Chi-squared test via 2xk contingency table (handles missing categories)."""
    categories = list(set(reference.unique()) | set(current.unique()))
    ref_counts = reference.value_counts().reindex(categories, fill_value=0)
    cur_counts = current.value_counts().reindex(categories, fill_value=0)

    table = np.array([ref_counts.to_numpy(), cur_counts.to_numpy()])
    statistic, p_value, _, _ = stats.chi2_contingency(table)
    return {
        "test": "chi2",
        "statistic": statistic,
        "p_value": p_value,
        "drift_detected": p_value < significance,
    }


def domain_classifier_drift(reference, current, threshold=0.55):
    """Multivariate drift test: AUC > threshold means samples are distinguishable."""
    combined = pd.concat(
        [reference.assign(_domain=0), current.assign(_domain=1)],
        ignore_index=True,
    )
    X, y = combined.drop(columns=["_domain"]), combined["_domain"]
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    mean_auc = cross_val_score(clf, X, y, cv=5, scoring="roc_auc").mean()
    return {
        "test": "domain_classifier",
        "auc": float(mean_auc),
        "drift_detected": mean_auc > threshold,
    }
```

### Statistical Test Selection

| Test | Data Type | Best For | Sensitivity |
|------|-----------|----------|-------------|
| PSI | Numerical | Production monitoring (stable bins) | Medium |
| KS Test | Numerical | General distribution shifts | High |
| Chi-Squared | Categorical | Category frequency shifts | Medium |
| Wasserstein | Numerical | Magnitude of distribution shift | High |
| KL Divergence | Both | Information loss (asymmetric) | High |
| JS Divergence | Both | Symmetric distribution comparison | Medium |
| MMD | Multivariate | High-dimensional embeddings/features | High |
| Domain Classifier | Multivariate | Complex feature-interaction drift | Very High |

## 4. Drift Pipeline & Automated Retraining Trigger

```python
from datetime import datetime, timezone


class DriftDetector:
    def __init__(self, reference_data, config):
        self.reference = reference_data
        self.config = config
        self.history = []

    def detect(self, current_data):
        results = {"timestamp": datetime.now(timezone.utc), "features": {}}
        for col, spec in self.config["features"].items():
            if spec["type"] == "numerical":
                psi = calculate_psi(self.reference[col], current_data[col])
                ks = ks_drift_test(self.reference[col], current_data[col])
                results["features"][col] = {
                    "psi": psi,
                    "ks_statistic": ks["statistic"],
                    "ks_p_value": ks["p_value"],
                    "drift_detected": psi > 0.2 or ks["drift_detected"],
                }
            elif spec["type"] == "categorical":
                chi2 = chi2_drift_test(self.reference[col], current_data[col])
                results["features"][col] = {
                    "chi2_statistic": chi2["statistic"],
                    "chi2_p_value": chi2["p_value"],
                    "drift_detected": chi2["drift_detected"],
                }

        drifted = sum(1 for f in results["features"].values() if f["drift_detected"])
        total = len(results["features"])
        results["drift_score"] = drifted / total if total else 0.0
        results["drift_detected"] = results["drift_score"] > self.config.get("threshold", 0.3)
        self.history.append(results)
        return results

    def recommend_action(self, results):
        score = results["drift_score"]
        if score > 0.5:
            return "RETRAIN: Significant drift in >50% of features"
        if score > 0.3:
            return "INVESTIGATE: Moderate drift in 30-50% of features"
        if score > 0.1:
            return "MONITOR: Minor drift, increase check frequency"
        return "OK: No significant drift"


def should_retrain(drift_results, performance_metrics=None, config=None):
    config = config or {
        "drift_threshold": 0.3,
        "performance_drop_threshold": 0.05,
    }
    reasons = []
    if drift_results["drift_score"] > config["drift_threshold"]:
        reasons.append(f"Drift score {drift_results['drift_score']:.2f} > {config['drift_threshold']}")
    if performance_metrics:
        drop = performance_metrics["baseline_accuracy"] - performance_metrics["current_accuracy"]
        if drop > config["performance_drop_threshold"]:
            reasons.append(f"Accuracy dropped by {drop:.4f}")
    return {"retrain": bool(reasons), "reasons": reasons}
```

## 5. Performance Monitoring & Ground Truth

```python
from datetime import datetime, timezone
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)


class ModelPerformanceMonitor:
    def __init__(self, model_name, metric_thresholds):
        self.model_name = model_name
        self.thresholds = metric_thresholds
        self.history = []

    def evaluate(self, y_true, y_pred, y_prob=None):
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred, average="weighted"),
            "precision": precision_score(y_true, y_pred, average="weighted"),
            "recall": recall_score(y_true, y_pred, average="weighted"),
        }
        if y_prob is not None:
            metrics["auc_roc"] = roc_auc_score(y_true, y_prob, multi_class="ovr")

        violations = [
            {
                "metric": k,
                "value": v,
                "threshold": self.thresholds[k],
                "severity": "critical" if v < self.thresholds[k] * 0.9 else "warning",
            }
            for k, v in metrics.items()
            if k in self.thresholds and v < self.thresholds[k]
        ]
        self.history.append({"timestamp": datetime.now(timezone.utc), **metrics})
        return metrics, violations


class GroundTruthCollector:
    """Match delayed ground truth labels back to logged predictions."""

    def __init__(self, storage_backend):
        self.storage = storage_backend

    def log_prediction(self, prediction_id, features, prediction, timestamp):
        self.storage.save({
            "prediction_id": prediction_id,
            "features": features,
            "prediction": prediction,
            "timestamp": timestamp,
            "ground_truth": None,
            "feedback_received": False,
        })

    def add_ground_truth(self, prediction_id, ground_truth, feedback_timestamp):
        record = self.storage.get(prediction_id)
        record["ground_truth"] = ground_truth
        record["feedback_received"] = True
        record["feedback_delay_hours"] = (
            feedback_timestamp - record["timestamp"]
        ).total_seconds() / 3600
        self.storage.update(record)

    def compute_metrics(self, start_date, end_date):
        records = self.storage.query(
            start_date=start_date, end_date=end_date, feedback_received=True
        )
        y_true = [r["ground_truth"] for r in records]
        y_pred = [r["prediction"] for r in records]
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "sample_size": len(records),
            "avg_feedback_delay_hours": float(
                np.mean([r["feedback_delay_hours"] for r in records])
            ),
        }
```

### Metrics Catalog

| Model Type | Key Metrics |
|------------|-------------|
| Classification | Accuracy, F1, Precision, Recall, AUC-ROC, Log Loss |
| Regression | RMSE, MAE, MAPE, R², Residual distribution |
| Ranking | NDCG, MAP, MRR, Hit Rate |
| Recommendation | Precision@K, Recall@K, Diversity, Coverage |

## 6. Prometheus Metrics & Alerting

```python
from prometheus_client import Counter, Histogram, Gauge

PREDICTION_TOTAL = Counter(
    "model_predictions_total", "Total predictions made",
    ["model_name", "model_version", "status"],
)
PREDICTION_LATENCY = Histogram(
    "model_prediction_latency_seconds", "Prediction latency",
    ["model_name"],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)
PREDICTION_VALUE = Histogram(
    "model_prediction_value", "Distribution of prediction values",
    ["model_name"],
    # Set explicit buckets matching prediction range (e.g. probabilities 0-1)
    buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)
MODEL_ACCURACY = Gauge(
    "model_accuracy", "Current model accuracy",
    ["model_name", "model_version"],
)


def track_prediction(model_name, version, prediction, latency, success=True):
    status = "success" if success else "error"
    PREDICTION_TOTAL.labels(model_name, version, status).inc()
    PREDICTION_LATENCY.labels(model_name).observe(latency)
    PREDICTION_VALUE.labels(model_name).observe(prediction)
```

```yaml
# alerts/model_alerts.yaml (schema consumed by scripts/setup_alerts.py)
rules:
  - name: model_accuracy_degraded
    metric: model_accuracy
    condition: lt
    threshold: 0.85
    severity: warning
    cooldown_minutes: 60
    channels: [slack, email]
    message: "Model accuracy dropped below 85%"

  - name: model_accuracy_critical
    metric: model_accuracy
    condition: lt
    threshold: 0.75
    severity: critical
    cooldown_minutes: 30
    channels: [slack, webhook]
    message: "CRITICAL: Model accuracy below 75%"

  - name: high_latency
    metric: model_prediction_latency_p99
    condition: gt
    threshold: 0.5
    severity: warning
    cooldown_minutes: 15
    channels: [slack]
    message: "P99 latency exceeds 500ms"

  - name: prediction_volume_drop
    metric: model_predictions_total_rate
    condition: lt
    threshold: 100
    severity: warning
    cooldown_minutes: 30
    channels: [slack]
    message: "Prediction volume dropped significantly"
```

## Best Practices

1. **Monitor inputs, outputs, and volume together** — input drift predicts degradation; volume drops flag upstream outages.
2. **Combine univariate and multivariate tests** — pair per-feature PSI/KS/chi² with a domain classifier or MMD.
3. **Adjust for multiple testing** — apply Bonferroni or FDR correction when scanning many features.
4. **Choose stable reference windows** — separate seasonal shifts from genuine drift.
5. **Monitor by segment** — aggregate metrics hide subgroup regressions.
6. **Set explicit Histogram buckets** for prediction values (default buckets assume latencies).
7. **Always collect ground truth** — proxy estimates never replace delayed actual labels.
8. **Gate automated retraining** — pair drift thresholds with human review or cooldown windows and track alert false-positive rates weekly.

## Scripts

- `scripts/monitor_model.py` — Evidently + Whylogs monitoring pipeline
- `scripts/setup_alerts.py` — Alert configuration and Prometheus rule generator
- `scripts/detect_drift.py` — Multi-test drift detection pipeline
- `scripts/drift_monitor.py` — Continuous drift monitoring service

## References

- [references/REFERENCE.md](references/REFERENCE.md) — Monitoring tool comparisons, Grafana dashboard design, infrastructure patterns, and production runbooks
- [references/drift-detection.md](references/drift-detection.md) — Drift taxonomy, statistical test details, window strategies, multiple-testing correction, false-positive management, and retraining strategies

## Related Skills

- **Upstream:** `model-serving` (prediction logs, latency/error streams), `ml-cicd` (training baselines per `skills/ml-cicd/references/ARTIFACT_CONTRACT.md`), `data-pipelines` (schema checks upstream of drift)
- **Downstream:** `model-training` (retraining loop triggered by drift/decay), `ml-pipelines` (automated retraining DAGs)
- **See also:** `observability` (explainability, tracing, slice/fairness diagnostics, and LLM monitoring)
