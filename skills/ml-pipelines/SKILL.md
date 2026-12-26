---
name: ml-pipelines
description: >
  Orchestrate end-to-end ML pipelines and track experiments across Apache Airflow 3.x, Prefect, Kubeflow,
  Dagster, ZenML, MLflow 3.x, and Weights & Biases. Covers DAG design patterns, cron/event-driven/hybrid
  scheduling, fan-out/fan-in dependencies, XCom vs artifact store passing, retries and alerting, DAG validation
  tests, experiment logging, auto-logging, nested HPO runs, run comparison, and reproducibility tracking.
  Use when building or scheduling ML DAGs, comparing or migrating orchestrators, debugging retries, or setting
  up experiment tracking infrastructure; for git-triggered CI/CD, PR quality gates, and model registry
  promotion/rollback, use `ml-cicd`.
---

# ML Pipelines & Experiment Tracking

Design, schedule, execute, and track reproducible ML workflows—combining orchestration (turning ingestion, validation, features, training, evaluation, and registration into reliable DAGs) with systematic experiment tracking (recording params, metrics, artifacts, code, and data hashes for every run).

## When to Use

- Building or scheduling training, batch inference, feature, or monitoring DAGs
- Choosing between or migrating across Airflow, Prefect, Kubeflow, Dagster, and ZenML
- Configuring retries, failure callbacks, XCom/artifact passing, and Prometheus alerting
- Setting up MLflow or Weights & Biases experiment tracking, auto-logging, and nested HPO sweeps
- Comparing runs, ensuring reproducibility, or validating DAG definitions in CI

## 1. Pipeline Design Patterns

```
Training:   Ingest -> Validate -> Features -> Split -> Train (track run) -> Evaluate -> Gate -> Register
Inference:  Load Model -> Fetch Data -> Predict -> Store Results -> Log for Monitoring
Feature:    Ingest -> Transform -> Validate -> Write to Feature Store (point-in-time correct)
Monitoring: Predictions + Actuals -> Drift & Metrics -> Alert / Trigger Retraining
```

Core principles: keep each step **idempotent and independently testable**; persist large artifacts (datasets, models, predictions) in object storage (S3/GCS/ADLS) and pass URIs; parameterize runs (dataset version, config, target env); enforce an evaluation gate before registration.

## 2. Orchestrator Comparison

| Criterion | Airflow | Kubeflow | Prefect | Dagster | ZenML |
|-----------|---------|----------|---------|---------|-------|
| **Best for** | General orchestration | K8s-native ML | Python-native flows | Data asset lineage | Multi-orchestrator abstraction |
| **Learning curve** | Moderate | Steep | Low | Moderate | Low |
| **K8s required** | No | Yes | No | No | No |
| **Dynamic pipelines** | Good (2.3+) | Limited | Excellent | Good | Good |
| **Data lineage** | Limited | Limited | Moderate | Excellent | Good |
| **Managed** | Astronomer, MWAA, Composer | Vertex AI | Prefect Cloud | Dagster Cloud | ZenML Cloud |

Deep dives for Kubeflow, Prefect (v3 declarative cache policies), Dagster, and ZenML live in [references/REFERENCE.md](references/REFERENCE.md).

## 3. Apache Airflow 3.x for ML

Key Airflow 3.x breaking changes preserved in the examples below:
- `schedule=` (removed `schedule_interval`), pinned `start_date` (removed `days_ago`)
- `airflow.sdk.Asset` (renamed `Dataset`, still a deprecated alias)
- `airflow.providers.cncf.kubernetes.operators.pod.KubernetesPodOperator` with typed `container_resources` and `on_finish_action`
- `airflow.providers.standard.operators.trigger_dagrun.TriggerDagRunOperator`

```python
from datetime import datetime, timedelta
from airflow import DAG
from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.providers.amazon.aws.sensors.s3 import S3KeySensor
from airflow.sdk import Asset
from kubernetes.client import models as k8s

raw_data_asset = Asset("s3://ml-data/incoming/")

default_args = {
    "owner": "ml-team",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "retry_exponential_backoff": True,
    "max_retry_delay": timedelta(minutes=30),
    "execution_timeout": timedelta(hours=2),
}

with DAG(
    dag_id="ml_training_pipeline",
    default_args=default_args,
    schedule="0 2 * * *",   # or schedule=[raw_data_asset] for event-driven
    start_date=datetime(2025, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["ml", "training"],
) as dag:
    wait = S3KeySensor(
        task_id="wait_for_data",
        bucket_name="ml-data",
        bucket_key="incoming/{{ ds }}/data.parquet",
        poke_interval=300, timeout=3600, mode="reschedule",
    )
    gpu_train = KubernetesPodOperator(
        task_id="gpu_training",
        name="gpu-training-pod",
        namespace="ml-workloads",
        image="ml-training:latest",
        container_resources=k8s.V1ResourceRequirements(
            requests={"cpu": "4", "memory": "16Gi", "nvidia.com/gpu": "1"},
            limits={"cpu": "8", "memory": "32Gi", "nvidia.com/gpu": "1"},
        ),
        on_finish_action="delete_pod",
        get_logs=True,
    )
    trigger_deploy = TriggerDagRunOperator(
        task_id="trigger_deploy",
        trigger_dag_id="deploy_pipeline",
        wait_for_completion=True,
    )
    wait >> gpu_train >> trigger_deploy
```

- **XCom discipline**: XCom limits depend on the metadata DB backend (MySQL `BLOB` ~64 KB, PostgreSQL `bytea` ~1 GB). Keep XComs to small dicts (metrics, URIs, run IDs); write DataFrames/models to S3/GCS or use a custom XCom backend.
- **Avoid parse-time work**: never import heavy ML libraries or load data at DAG top level.

## 4. Scheduling, Dependencies & Error Handling

- **Scheduling**: cron (`0 2 * * *`) for regular retrains; `Asset` outlets/schedules for irregular data drops; hybrid (`ShortCircuitOperator` on a cron schedule) to skip runs when no new data arrived.
- **Dependencies**:
  - Linear: `ingest >> validate >> features >> train >> evaluate >> register`
  - Fan-out / fan-in: `train >> [eval_accuracy, eval_fairness, eval_latency] >> register`, or dynamic TaskFlow mapping: `results = train_single.expand(config=configs)`.
  - Cross-DAG: `TriggerDagRunOperator` (shown in §3).
- **Retries & failure handling**: configure exponential backoff, attach `on_failure_callback` (Slack/PagerDuty with `dag_id`, `task_id`, `exception`, `log_url`), and use fallback-to-champion logic when non-critical retraining fails.

```python
# Event-driven producer/consumer & hybrid short-circuit patterns
from airflow.operators.python import PythonOperator, ShortCircuitOperator
from airflow.sdk import Asset

data_landing = Asset("s3://ml-data/incoming/")

# Producer DAG updates the asset; consumer DAG triggers on it
with DAG("data_producer", schedule="0 1 * * *", start_date=datetime(2025, 1, 1), catchup=False):
    PythonOperator(task_id="produce_data", python_callable=produce_data_fn, outlets=[data_landing])

with DAG("smart_training", schedule="0 */4 * * *", start_date=datetime(2025, 1, 1), catchup=False):
    check = ShortCircuitOperator(task_id="check_data", python_callable=check_new_data)
    train = PythonOperator(task_id="train", python_callable=train_model_fn)
    check >> train  # skips downstream tasks if check_new_data returns False
```

## 5. Experiment Tracking (MLflow 3.x & W&B)

### 5.1 Basic MLflow Run, Auto-Logging & Nested HPO Runs

Use `name="model"` in MLflow 3.x (positional `artifact_path` is deprecated). HuggingFace Transformers has no `mlflow.transformers.autolog()`—use `mlflow.autolog()` or the `Trainer` `MLflowCallback`.

```python
import hashlib, platform, subprocess, mlflow, optuna
import pandas as pd
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("recommendation-model")

# Standard manual run (params, stepped metrics, artifacts, tags, model)
with mlflow.start_run(run_name="baseline-v1") as run:
    mlflow.log_params({"learning_rate": 0.001, "batch_size": 32, "model_type": "random_forest"})
    mlflow.log_metric("accuracy", 0.95)
    for epoch, loss_val in enumerate([0.82, 0.54, 0.39]):
        mlflow.log_metric("loss", loss_val, step=epoch)
    mlflow.log_artifact("confusion_matrix.png")
    mlflow.set_tags({"team": "recommendation", "dataset_version": "v2.1"})
    mlflow.sklearn.log_model(model, name="model")

# Auto-logging baselines (sklearn, pytorch, tensorflow, xgboost, lightgbm)
mlflow.sklearn.autolog()

# Nested HPO sweep with reproducibility metadata
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=20)

with mlflow.start_run(run_name="hpo-sweep") as parent:
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    data_hash = hashlib.md5(open("data/train.parquet", "rb").read()).hexdigest()
    mlflow.set_tags({"git_commit": git_sha, "data_hash": data_hash, "python": platform.python_version()})
    mlflow.log_artifact("requirements.txt")

    for trial in study.trials:
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            mlflow.log_params(trial.params)
            mlflow.log_metric("f1_weighted", trial.value)

    mlflow.log_params(study.best_params)
    mlflow.log_metric("best_f1_weighted", study.best_value)
    mlflow.sklearn.log_model(best_model, name="model")

# Query & compare runs
client = MlflowClient()
runs = client.search_runs(
    experiment_ids=["1"],
    filter_string="metrics.f1_weighted > 0.85",
    order_by=["metrics.f1_weighted DESC"],
    max_results=10,
)
df = pd.DataFrame([{"run_id": r.info.run_id, **r.data.params, **r.data.metrics} for r in runs])
```

### 5.2 Wiring MLflow Inside an Airflow Task (XCom Handoff)

Pass only small identifiers (`run_id`, `model_uri`) via XCom so downstream `evaluate` and `register` tasks attach metrics and register the exact tracked run:

```python
def train_task_fn(**context):
    import mlflow
    mlflow.set_tracking_uri("http://mlflow:5000")
    mlflow.set_experiment("churn-model")
    with mlflow.start_run(run_name=f"train-{context['ds']}") as run:
        model, metrics = fit_and_score()
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, name="model")
        context["ti"].xcom_push(key="run_id", value=run.info.run_id)
        return {"run_id": run.info.run_id, "model_uri": f"runs:/{run.info.run_id}/model", **metrics}

def evaluate_task_fn(**context):
    import mlflow
    info = context["ti"].xcom_pull(task_ids="train_model", key="return_value")
    test_f1 = score_holdout(mlflow.sklearn.load_model(info["model_uri"]))
    with mlflow.start_run(run_id=info["run_id"]):
        mlflow.log_metric("test_f1", test_f1)
    if test_f1 < 0.85:
        raise ValueError(f"Gate failed: test_f1={test_f1:.3f} < 0.85")
    return info["run_id"]
```

Start a shared remote tracking server with a DB backend + object store:

```bash
mlflow server \
  --backend-store-uri postgresql://user:pass@host/mlflow \
  --default-artifact-root s3://mlflow-artifacts/ \
  --host 0.0.0.0 --port 5000
```

### 5.3 Weights & Biases

```python
import wandb

wandb.init(project="recommendation-model", name="baseline-v1", config={"lr": 1e-3, "epochs": 20})
wandb.log({"loss": 0.42, "f1_weighted": 0.91})
artifact = wandb.Artifact("model", type="model")
artifact.add_file("model.joblib")
wandb.log_artifact(artifact)
wandb.finish()
```

### 5.4 Tracking Tool Selection

Use **MLflow** as the default OSS/framework-agnostic backend (pairs directly with `ml-cicd` registry), **W&B** for collaborative deep-learning visualizations and tables, or managed offerings (SageMaker Managed MLflow, Vertex Experiments) when cloud-native IAM/ops matter. See [references/experiment-tracking.md](references/experiment-tracking.md) for full comparisons.

## 6. Pipeline Testing & Monitoring

- **DAG validation test** (run in CI on every PR):

```python
def test_dags_load_cleanly():
    from airflow.models import DagBag
    bag = DagBag(dag_folder="dags/", include_examples=False)
    assert len(bag.import_errors) == 0
    dag = bag.get_dag("ml_training_pipeline")
    assert dag is not None and "gpu_training" in dag.task_ids
```

- **Monitoring & alerts**: Airflow emits **StatsD** metrics with `dag_id` embedded in metric names (`dagrun.duration.success.<dag_id>`, `ti.finish.<dag_id>.<task_id>.<state>`). Place `statsd_exporter` in front of Airflow to lift `dag_id`, `task_id`, and `state` into Prometheus labels before writing alert rules. Verify active metric names with `airflow config list --section metrics`.

```yaml
# statsd_exporter mapping
mappings:
  - match: "airflow.dagrun.duration.*.*"
    name: "airflow_dagrun_duration_${1}"
    labels: { dag_id: "$2" }
  - match: "airflow.ti.finish.*.*.*"
    name: "airflow_ti_finish"
    labels: { dag_id: "$1", task_id: "$2", state: "$3" }
```

```yaml
# Prometheus alerting rules (names produced by the mapping above)
groups:
  - name: ml_pipeline_alerts
    rules:
      - alert: PipelineFailureRate
        expr: |
          sum(rate(airflow_ti_finish{dag_id="training_pipeline", state="failed"}[1h]))
          /
          sum(rate(airflow_ti_finish{dag_id="training_pipeline"}[1h])) > 0.3
        for: 10m
        labels:
          severity: critical
        annotations:
          summary: "Training pipeline task failure rate > 30%"

      - alert: PipelineRunTooSlow
        expr: |
          airflow_dagrun_duration_success{dag_id="training_pipeline", quantile="0.9"} > 7200
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "Training pipeline P90 runtime exceeds 2 hours"
```

## Quick Reference

| Area | Guidance |
|------|----------|
| **Scheduling** | Cron for predictable cadence, `Asset` for data drops, `ShortCircuitOperator` for hybrid |
| **Data passing** | Small metadata/URIs via XCom; datasets/models in S3/GCS |
| **Isolation** | Container-per-step (`KubernetesPodOperator` / KFP components) |
| **Experiment logging** | Auto-log baseline + flat metric names + git SHA + data hash + `requirements.txt` |
| **HPO runs** | Nested MLflow runs under a sweep parent run |
| **Monitoring** | StatsD → `statsd_exporter` → Prometheus failure-rate and P90 duration alerts |
| **Migration** | Extract pure-Python step logic first; run old and new orchestrators in parallel |

## Best Practices

1. **Keep DAG steps idempotent and pure**—separate orchestration glue from ML business logic.
2. **Pass URIs, never payloads**, through XCom or task returns.
3. **Standardize flat metric names** across tracking, evaluation, and registry gates (`accuracy`, `f1_weighted`, `rmse`).
4. **Log full reproducibility context** (git SHA, data hash, seeds, pinned dependencies) on every run.
5. **Pin `start_date` and set `catchup=False`, `max_active_runs=1`** on retraining DAGs.
6. **Use exponential backoff retries and alerting callbacks** on failure paths.
7. **Validate DAG parsing and unit-test step functions in CI** before deploying workflows.
8. **Run a remote tracking server** (Postgres + S3/GCS) instead of local SQLite/files for teams.

## Scripts

- `scripts/airflow_pipeline.py` — Executable Airflow DAG for end-to-end training, validation, evaluation, and conditional registration.
- `scripts/prefect_pipeline.py` — Parameterized Prefect flow with caching, retries, and deployment config.
- `scripts/mlflow_tracker.py` — MLflow tracking wrapper with auto-logging and reproducibility helpers.
- `scripts/experiment_compare.py` — Query, compare, and report on MLflow experiment runs.

## References

- [references/REFERENCE.md](references/REFERENCE.md) — Orchestrator deep dives (Kubeflow, Prefect v3, Dagster, ZenML), dynamic pipelines, caching, environment isolation, migration guides, testing strategies, production checklist, and troubleshooting.
- [references/experiment-tracking.md](references/experiment-tracking.md) — Tracking tool comparison (MLflow, W&B, Neptune, Comet), MLflow architecture, SageMaker Managed MLflow, HPO search strategies, reproducibility checklist, and common pitfalls.

## Related Skills

- **`data-pipelines`** — Upstream ingestion and validation stages orchestrated inside DAGs.
- **`features`** — Feature pipeline steps feeding training and batch inference.
- **`model-training`** — Training loops executed inside pipeline tasks and tracked via MLflow/W&B.
- **`ml-cicd`** — Consumes logged runs to register/promote models and deploys DAG definitions via CI.
- **`ml-testing`** — Unit, contract, and integration test patterns for pipeline steps.
- **`model-monitoring`** — Downstream monitoring pipelines that trigger closed-loop retraining.
