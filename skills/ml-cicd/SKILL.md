---
name: ml-cicd
description: >
  End-to-end CI/CD and model registry lifecycle for ML models. Covers PR slice CI, versioned quality gates,
  GitHub Actions workflows with OIDC, MLflow 3.x aliases and model packaging (ONNX, TorchScript, SavedModel,
  joblib), lineage and model cards, SageMaker Pipelines (SDK v3) and Model Registry approval workflows,
  EventBridge deploy-on-approval automation, container build patterns, and rollback strategy. Use when building
  git-triggered ML CI/CD workflows, registering or versioning models, promoting models dev->staging->prod,
  packaging model artifacts, or setting up automated deployment and rollback; for DAG orchestration and
  experiment tracking use `ml-pipelines`, and for pytest/behavioral test suites use `ml-testing`.
---

# ML CI/CD & Model Registry

ML CI/CD adds a third axis to software delivery: alongside code and config, the *model artifact* (code + data + hyperparameters) must be packaged, versioned, gated, promoted through a registry, deployed, and rolled back cleanly. The **registry is the promotion boundary**—pipelines move registry state (aliases or approval status), and deployment automation reacts to it.

## When to Use

- Setting up fast PR CI (`train-on-PR` with a fixed data slice) and versioned quality gates
- Registering, versioning, packaging, and documenting models (signatures, lineage, model cards)
- Automating `dev -> staging -> prod` promotion with GitHub Actions + OIDC
- Building SageMaker Pipelines (SDK v3 `ModelTrainer`) and Model Registry approval triggers
- Choosing container build patterns (baked-in model vs model-at-startup) and designing rollback

## 1. Stage Map

```
 PR opened                  push to main                 model approved
     |                           |                            |
 [CI: fast, <15 min]        [CD: full candidate]         [CD: release]
 lint + unit tests          full training run            deploy to staging
 train on data slice        evaluate vs holdout          smoke test endpoint
 quality gates              register-if-better           manual approval gate
 (ml-testing)               package + model card         deploy to prod (model-serving)
                                                         post-deploy checks (model-monitoring)
```

- **PR CI stays fast**: train on a small versioned stratified slice (5–10%) to catch broken code and regressions—full training runs only on `main` or nightly schedules.
- **Gates are pipeline stages**: encode thresholds from `ml-testing` in `ci/gates.yaml` so failures block the job directly.
- **Deploys react to registry state**: never promote from a laptop against prod; audit trails live in the pipeline run + registry history.

## 2. Quality Gates on Pull Requests

```yaml
# ci/gates.yaml
gates:
  min_f1_weighted: 0.80
  max_regression_vs_main: 0.02
  max_p95_latency_ms: 100
  max_model_size_mb: 500
```

```python
# ci/check_gates.py
import argparse, json, sys, yaml

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="ci/gates.yaml")
parser.add_argument("--metrics", default="output/metrics.json")
args = parser.parse_args()

gates = yaml.safe_load(open(args.config))["gates"]
metrics = json.load(open(args.metrics))

failures = []
if metrics["f1_weighted"] < gates["min_f1_weighted"]:
    failures.append(f"f1 {metrics['f1_weighted']:.3f} < {gates['min_f1_weighted']}")
if metrics["p95_latency_ms"] > gates["max_p95_latency_ms"]:
    failures.append(f"p95 {metrics['p95_latency_ms']:.1f}ms > {gates['max_p95_latency_ms']}ms")

if failures:
    print("GATE FAILURES:\n  " + "\n  ".join(failures))
    sys.exit(1)
print("All gates passed.")
```

## 3. Model Packaging, Versioning, Lineage & Model Cards

See [references/ARTIFACT_CONTRACT.md](references/ARTIFACT_CONTRACT.md) for the exact repo-wide artifact layout and metric schema consumed by training, registry, serving, and monitoring scripts.

### 3.1 Packaging Formats & Signatures

| Format | Cross-Framework | Runtime / Target | Best For |
|--------|-----------------|------------------|----------|
| **ONNX** | Yes | ONNX Runtime (CPU/GPU/Edge) | Cross-platform portability |
| **TorchScript** | No (PyTorch) | Triton, C++ runtime (TorchServe archived) | Low-latency PyTorch serving |
| **SavedModel** | No (TF) | TF Serving, TF-TRT, TFLite | TensorFlow/mobile/edge |
| **joblib** | No (sklearn/XGB/LGBM) | Python services | Simple tabular serving |

Always log input/output **signatures** and an `input_example`. In **MLflow 3.x**, pass `name="model"` (positional `artifact_path` is deprecated):

```python
import hashlib, joblib, mlflow, torch
from mlflow.models.signature import infer_signature
from mlflow.tracking import MlflowClient

# MLflow 3.x logging with signature + registration
signature = infer_signature(X_train, model.predict(X_train))
mlflow.sklearn.log_model(
    model,
    name="model",
    signature=signature,
    input_example=X_train[:5],
    registered_model_name="recommendation-model",
)

# Register an existing run and annotate metadata
client = MlflowClient()
result = mlflow.register_model(f"runs:/{run_id}/model", "recommendation-model")
client.update_model_version(
    name="recommendation-model",
    version=result.version,
    description="XGBoost model trained on user behavior data v2.1",
)
client.set_model_version_tag("recommendation-model", result.version, "dataset_version", "v2.1")

# Content-hashed semantic version tag
def generate_version(model_path, major=2, minor=1, patch=0):
    h = hashlib.sha256(open(model_path, "rb").read()).hexdigest()[:8]
    return f"v{major}.{minor}.{patch}-{h}"

# Cross-platform exports
torch.onnx.export(
    pytorch_model, dummy_input, "model.onnx", opset_version=17,
    input_names=["input"], output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
)
torch.jit.script(pytorch_model).save("model.pt")
tf_model.save("saved_model/")
joblib.dump(model, "model.joblib")
```

### 3.2 Lineage & Model Card Generation

Track data hash/source/row count, feature pipeline version, git commit/branch, and `requirements.txt` as tags/artifacts on the run, then emit a markdown model card for every production candidate:

```python
from mlflow.tracking import MlflowClient

def log_model_lineage(run_id, data_source, feature_pipeline):
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tag("data.source", data_source)
        mlflow.set_tag("data.version", compute_data_hash(data_source))
        mlflow.set_tag("data.row_count", str(get_row_count(data_source)))
        mlflow.set_tag("features.pipeline_version", feature_pipeline.version)
        mlflow.set_tag("features.feature_count", str(len(feature_pipeline.features)))
        mlflow.set_tag("code.git_commit", get_git_commit())
        mlflow.set_tag("code.git_branch", get_git_branch())
        mlflow.log_artifact("requirements.txt")

def generate_model_card(model_name: str, version: str) -> str:
    client = MlflowClient()
    mv = client.get_model_version(model_name, version)
    run = client.get_run(mv.run_id)
    metrics_md = "\n".join(f"- **{k}**: {v:.4f}" for k, v in run.data.metrics.items())
    return (
        f"# Model Card: {model_name} v{version}\n\n"
        f"- **Framework**: {run.data.params.get('model_type', 'unknown')}\n"
        f"- **Owner**: {run.data.tags.get('trained_by', 'unknown')}\n"
        f"- **Data**: {run.data.tags.get('data.source', 'N/A')} ({run.data.tags.get('data.version', 'N/A')})\n"
        f"- **Git SHA**: {run.data.tags.get('code.git_commit', 'N/A')}\n\n"
        f"## Metrics\n{metrics_md}\n\n"
        f"## Intended Use / Limitations / Ethical Considerations\n"
        f"[Complete before promoting to @champion]\n"
    )
```

## 4. Promotion Workflows (MLflow 3.x & SageMaker)

**MLflow 3.x uses aliases, not stages** (stages were deprecated in 2.9 and removed in 3.x). Reassigning an alias atomically demotes the previous holder; archive old versions with a tag:

```python
import mlflow
from mlflow import MlflowClient

client = MlflowClient()

def promote_with_gates(model_name: str, version: str, target_alias: str = "champion", min_f1: float = 0.85):
    mv = client.get_model_version(model_name, version)
    metrics = client.get_run(mv.run_id).data.metrics

    if metrics.get("test_f1", 0) < min_f1:
        raise ValueError(f"test_f1 {metrics.get('test_f1')} < {min_f1}")
    if mv.tags.get("data_validated") != "true":
        raise ValueError("Missing tag data_validated=true")

    try:
        current = client.get_model_version_by_alias(model_name, target_alias)
        prod_f1 = client.get_run(current.run_id).data.metrics.get("test_f1", 0)
        if metrics["test_f1"] <= prod_f1:
            raise ValueError(f"Candidate {metrics['test_f1']} <= champion {prod_f1}")
        old_version = current.version
    except Exception:
        old_version = None

    client.set_registered_model_alias(model_name, target_alias, version)
    if old_version:
        client.set_model_version_tag(model_name, old_version, "status", "archived")

# Serving resolves aliases without code changes:
model = mlflow.pyfunc.load_model("models:/churn-model@champion")
```

**SageMaker Model Registry** uses `ModelApprovalStatus` (`PendingManualApproval` → `Approved`/`Rejected`) and `CustomerMetadataProperties` for lineage tags:

```python
import boto3

sm = boto3.client("sagemaker")
sm.update_model_package(ModelPackageArn=candidate_arn, ModelApprovalStatus="Approved")
```

## 5. GitHub Actions CI/CD Workflow (with OIDC)

Use `permissions: id-token: write` + `aws-actions/configure-aws-credentials@v4` with `role-to-assume` (no static cloud keys). GitHub's `environment: production` with required reviewers enforces the manual approval gate.

```yaml
# .github/workflows/ml-cicd.yml
name: ml-cicd
on:
  pull_request: { paths: ["src/**", "ci/**", "configs/**"] }
  push: { branches: [main] }

permissions:
  id-token: write
  contents: read

env:
  AWS_REGION: us-east-1

jobs:
  lint-and-unit:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12", cache: pip }
      - run: pip install -r requirements.txt -r requirements-dev.txt
      - run: ruff check src/ && ruff format --check src/ && pytest tests/unit -q

  train-and-evaluate:
    needs: lint-and-unit
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12", cache: pip }
      - run: pip install -r requirements.txt
      - run: |
          SLICE=$([ "${{ github.event_name }}" = "pull_request" ] && echo "--slice ci" || echo "")
          python src/train.py --config configs/train.yaml $SLICE --output ./output
      - run: python ci/check_gates.py --config ci/gates.yaml
      - uses: actions/upload-artifact@v4
        with: { name: model-and-metrics, path: output/ }

  register-if-better:
    if: github.ref == 'refs/heads/main'
    needs: train-and-evaluate
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/download-artifact@v4
        with: { name: model-and-metrics, path: output/ }
      - uses: aws-actions/configure-aws-credentials@v4
        with: { role-to-assume: "${{ vars.AWS_CICD_ROLE_ARN }}", aws-region: "${{ env.AWS_REGION }}" }
      - run: python ci/register_if_better.py --metrics output/metrics.json

  deploy-staging:
    needs: register-if-better
    runs-on: ubuntu-latest
    environment: staging
    steps:
      - uses: actions/checkout@v4
      - uses: aws-actions/configure-aws-credentials@v4
        with: { role-to-assume: "${{ vars.AWS_STAGING_ROLE_ARN }}", aws-region: "${{ env.AWS_REGION }}" }
      - run: python ci/deploy.py --target sagemaker --env staging --alias challenger
      - run: python ci/smoke_test.py --endpoint staging --requests 50 --max-p95-ms 200

  deploy-prod:
    needs: deploy-staging
    runs-on: ubuntu-latest
    environment: production   # required reviewers = manual gate
    steps:
      - uses: actions/checkout@v4
      - uses: aws-actions/configure-aws-credentials@v4
        with: { role-to-assume: "${{ vars.AWS_PROD_ROLE_ARN }}", aws-region: "${{ env.AWS_REGION }}" }
      - run: python ci/deploy.py --target sagemaker --env prod --alias champion
      - run: python ci/smoke_test.py --endpoint prod --requests 100 --max-p95-ms 150
```

## 6. Container Build Patterns

| Pattern | Image Contains | Rebuild Cadence | Best For |
|---------|---------------|-----------------|----------|
| **Baked-in model** | code + weights | Every model version | Immutable K8s deploys, small models, strict provenance |
| **Model-at-startup** | code only; pulls from registry/S3 by alias | Only on code change | Large models, instant promotion without rebuild |

Tag every image with **both** git SHA and model version (`myrepo/churn:git-abc1234-mv12`) so running containers trace directly to exact code and weights.

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY src/serve.py src/
COPY output/model.joblib model/
EXPOSE 8080
CMD ["python", "src/serve.py", "--model-path", "model/model.joblib", "--port", "8080"]
```

## 7. SageMaker Pipelines (SDK v3) & EventBridge Deploy-on-Approval

SageMaker Python SDK v3 removed `Estimator`, `Model`, and `Predictor`—build training steps with `ModelTrainer`:

```python
# pipeline.py -- sagemaker >= 3.0
from sagemaker.train import ModelTrainer
from sagemaker.train.configs import SourceCode, Compute
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import TrainingStep
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.parameters import ParameterString

input_data = ParameterString(name="InputDataS3", default_value="s3://bucket/train/")
trainer = ModelTrainer(
    training_image="763104351884.dkr.ecr.us-east-1.amazonaws.com/sklearn-training:1.4-cpu-py311",
    source_code=SourceCode(source_dir="./src", entry_script="train.py"),
    compute=Compute(instance_type="ml.m5.xlarge", instance_count=1),
)
train_step = TrainingStep(name="TrainModel", step_args=trainer.train(wait=False))
register_step = ModelStep(name="RegisterModel", step_args=...)  # approval_status="PendingManualApproval"

pipeline = Pipeline(name="churn-train-register", parameters=[input_data], steps=[train_step, register_step])
pipeline.upsert(role_arn=EXECUTION_ROLE)
pipeline.start()
```

Wire an **EventBridge rule** on model approval so approving a package *is* the release trigger:

```json
{
  "source": ["aws.sagemaker"],
  "detail-type": ["SageMaker Model Package State Change"],
  "detail": {
    "ModelPackageGroupName": ["churn"],
    "ModelApprovalStatus": ["Approved"]
  }
}
```

Target a Lambda or Step Functions state machine that deploys the newly approved package—handling GitHub-driven and console-driven approvals identically.

## 8. Rollback Strategy

- **Registry-level**: flip `@champion` back to `N-1` (MLflow) or redeploy the previous `Approved` package (SageMaker). Keep `N-1` approved; revoke only known-bad versions.
- **Serving-level**: retain previous endpoint config/variant for instant traffic shift via canary/blue-green weights (see `model-serving`).
- **Triggers**: auto-rollback only on unambiguous signals (5xx spike, latency SLO breach); page a human for quality/drift alarms from `model-monitoring`.
- **Rehearse quarterly**: run `scripts/promote_model.py --dry-run` against the prior version in staging.

```python
def rollback_model(model_name: str, target_version: str | None = None):
    """Roll back the @champion alias to a specific or immediately preceding version."""
    client = MlflowClient()
    current = client.get_model_version_by_alias(model_name, "champion")
    if target_version is None:
        versions = client.search_model_versions(f"name='{model_name}'")
        earlier = [v for v in versions if int(v.version) < int(current.version)]
        if not earlier:
            raise ValueError("No earlier versions available for rollback")
        target_version = max(earlier, key=lambda v: int(v.version)).version
    client.set_registered_model_alias(model_name, "champion", target_version)
    client.set_model_version_tag(model_name, current.version, "status", "rolled_back")
    return target_version
```

## Best Practices

1. **Train on a fixed slice in PR CI**; run full training only on `main` or nightly.
2. **Version quality gates** in `ci/gates.yaml` and fail the pipeline stage—never rely on review comments.
3. **Log signatures, flat metric names, and full lineage** on every registered run (follow `ARTIFACT_CONTRACT.md`).
4. **Use MLflow 3.x aliases (`@champion`, `@staging`) and `name=`**, never deprecated stages or positional `artifact_path`.
5. **Authenticate with OIDC**, never long-lived cloud keys in CI secrets.
6. **Generate model cards** and enforce manual approval (`environment: production`) before prod rollout.
7. **Tag container images with git SHA + model version** and smoke-test every deployment.
8. **Register only if better** than the current champion, and keep `N-1` ready for instant alias rollback.
9. **Generate workflow files** rather than hand-maintaining drifted copies across repos.

## Scripts

- `scripts/generate_ml_pipeline.py` — Emit GitHub Actions ML CI/CD workflows (`--registry mlflow|sagemaker`, `--deploy-target sagemaker|k8s|docker`, `--gates accuracy,latency[,size,regression]`, `--output`).
- `scripts/promote_model.py` — Registry-agnostic promotion/rollback (MLflow 3.x alias flip or SageMaker approval status), with `--dry-run`.
- `scripts/registry_manager.py` — MLflow Model Registry CLI (`register`, `compare`, `lineage`, `promote`, listing).
- `scripts/model_packager.py` — Model format conversion and packaging (ONNX, TorchScript, SavedModel, joblib).

## References

- [references/ARTIFACT_CONTRACT.md](references/ARTIFACT_CONTRACT.md) — Repo-wide interface contract across training, pipelines, registry, serving, and monitoring.
- [references/REFERENCE.md](references/REFERENCE.md) — CI/CD pipeline anatomy, multi-account environment strategy, OIDC setup, SageMaker Pipelines vs Step Functions vs GitHub Actions, EventBridge patterns, and canary/shadow rollouts.
- [references/model-registry.md](references/model-registry.md) — Registry tool comparison (MLflow, DVC, W&B, Vertex, SageMaker), semantic versioning, model cards, packaging format guide, and governance gates by stage.

## Related Skills

- **`ml-testing`** — Quality gates, behavioral tests, and contract checks enforced in CI.
- **`ml-pipelines`** — Training orchestration and experiment tracking producing candidate runs.
- **`model-training`** — Produces `model.joblib` and `training_report.json` matching `ARTIFACT_CONTRACT.md`.
- **`model-serving`** — Deployment targets, blue/green, and canary rollouts consuming `@champion`.
- **`model-monitoring`** — Post-deploy verification and rollback/retraining signals.
- **`ml-security`** — Artifact signing, provenance verification, and registry RBAC.
- **`llm-fine-tuning`** — Fine-tuned LLM artifacts follow the same registry and promotion workflow.
