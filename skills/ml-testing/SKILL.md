---
name: ml-testing
description: >
  Test traditional ML models, feature transforms, and data pipelines across the full ML testing pyramid.
  Covers Pandera data tests, model unit tests (shape, dtype, range, probability normalization, determinism),
  behavioral tests (invariance, directional, minimum functionality), quality-gate assertions (thresholds,
  regression, warmed-up p95 latency), pipeline integration and idempotency tests, property-based testing,
  and shadow testing. Use when writing pytest suites or behavioral/quality-gate assertions for classical ML
  code; for YAML data contracts and ingestion gates use `data-pipelines`, for git-triggered CI/CD workflow
  wiring and registry promotion use `ml-cicd`, and for LLM evaluation (RAGAS, LLM-as-judge) use `llm-evaluation`.
---

# ML Testing

Validate data quality, feature transforms, model behavior, latency SLAs, and end-to-end pipeline correctness before bad models reach production. For LLM-specific evaluation (RAGAS, LLM-as-judge, prompt benchmarks), use **`llm-evaluation`**.

## When to Use

- Writing pytest suites for training data, feature transforms, or trained model artifacts
- Adding behavioral tests (invariance, directional, minimum functionality) alongside offline metrics
- Defining automated CI/CD quality gates (thresholds, no-regression vs champion, p95 latency SLA)
- Verifying pipeline idempotency and end-to-end artifact generation before promotion

## 1. ML Testing Pyramid

| Layer | Scope | Speed / Cost | Examples |
|-------|-------|--------------|----------|
| **System** | End-to-end pipeline & serving endpoint | Slow / High | Fresh train → register → serve smoke test, shadow traffic |
| **Integration** | Component wiring & idempotency | Medium | Feature + train + artifact contract tests |
| **Model** | Quality, behavior, regression, latency | Fast–Medium | Invariance, directional, MFT, champion comparison, p95 SLA |
| **Feature / Transform** | Pipeline correctness & skew | Fast | Null handling, scaling, train/serve parity |
| **Data** | Schema, quality, freshness | Very fast / Cheap | Pandera schemas, uniqueness, target balance, staleness |

## 2. Data Tests (`pandera.pandas`)

Pandera 0.20+ splits backends—import `pandera.pandas as pa` explicitly (bare `import pandera as pa` is deprecated).

```python
import pandas as pd
import pandera.pandas as pa
import pytest

class TestDataQuality:
    @pytest.fixture
    def df(self):
        return pd.read_parquet("data/train.parquet")

    def test_schema_and_ranges(self, df):
        schema = pa.DataFrameSchema({
            "user_id": pa.Column(int, nullable=False, unique=True),
            "age": pa.Column(int, pa.Check.in_range(0, 150)),
            "target": pa.Column(int, pa.Check.isin([0, 1])),
        })
        schema.validate(df)

    def test_target_balance(self, df):
        ratio = df["target"].mean()
        assert 0.05 < ratio < 0.95, f"Severe imbalance: {ratio:.3f}"

    def test_freshness(self, df):
        max_ts = pd.to_datetime(df["timestamp"]).max()
        age_hours = (pd.Timestamp.now() - max_ts).total_seconds() / 3600
        assert age_hours < 48, f"Data is {age_hours:.1f}h old"
```

## 3. Model Unit & Behavioral Tests

Always compare prediction arrays with `np.testing.assert_array_equal` (bare `assert a == b` raises on multi-element arrays).

```python
import joblib
import numpy as np
import pytest

class TestModelAndBehavior:
    @pytest.fixture
    def model(self):
        return joblib.load("models/model.joblib")

    def test_contract_and_determinism(self, model):
        x = np.random.default_rng(42).normal(size=(1, 10))
        pred1, pred2 = model.predict(x), model.predict(x)
        assert pred1.shape == (1,) and pred1.dtype in (np.int64, np.float64)
        np.testing.assert_array_equal(pred1, pred2)
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(x)
            assert np.all((proba >= 0) & (proba <= 1))
            assert np.allclose(proba.sum(axis=1), 1.0)

    def test_batch_prediction(self, model):
        batch = np.random.default_rng(42).normal(size=(100, 10))
        assert model.predict(batch).shape == (100,)

    def test_invariance(self, model):
        """Irrelevant feature changes must not flip predictions."""
        base = np.array([[25, 50000, 1, 0, 0, 0, 0, 0, 0, 0]])
        perturbed = base.copy()
        perturbed[0, -1] = 1
        np.testing.assert_array_equal(model.predict(base), model.predict(perturbed))

    def test_directional(self, model):
        """Higher income should not lower approval probability."""
        low = np.array([[30, 30000, 1, 0, 0, 0, 0, 0, 0, 0]])
        high = np.array([[30, 100000, 1, 0, 0, 0, 0, 0, 0, 0]])
        assert model.predict_proba(high)[0, 1] >= model.predict_proba(low)[0, 1]
```

Include **Minimum Functionality Tests (MFTs)** for obvious positive/negative cases so regressions on core behavior fail immediately even if aggregate F1 looks flat.

## 4. Quality Gate & Latency Tests

Always **warm up** before timing, use `time.perf_counter()`, and assert on a **percentile** across many runs—single cold timings measure import/JIT/allocator noise and flake in CI.

```python
import time
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

class TestQualityGates:
    @pytest.fixture
    def bundle(self):
        model = joblib.load("models/model.joblib")
        df = pd.read_parquet("data/test.parquet")
        return model, df.drop("target", axis=1), df["target"]

    def test_f1_and_no_regression(self, bundle):
        model, X, y = bundle
        baseline = joblib.load("models/baseline.joblib")
        new_f1 = f1_score(y, model.predict(X), average="weighted")
        base_f1 = f1_score(y, baseline.predict(X), average="weighted")
        assert new_f1 >= 0.80, f"F1 {new_f1:.3f} < floor 0.80"
        assert new_f1 >= base_f1 - 0.01, f"Regression: {new_f1:.3f} < {base_f1:.3f} - 0.01"

    def test_p95_latency(self, bundle):
        model, X, _ = bundle
        sample = X[:1]
        for _ in range(10):
            model.predict(sample)
        timings = []
        for _ in range(100):
            t0 = time.perf_counter()
            model.predict(sample)
            timings.append((time.perf_counter() - t0) * 1000)
        p95 = float(np.percentile(timings, 95))
        assert p95 < 100, f"p95 latency {p95:.1f}ms exceeds 100ms SLA"
```

## 5. Pipeline Integration & Idempotency Tests

```python
def test_pipeline_end_to_end_and_idempotent(tmp_path):
    cfg = {"seed": 42, "data": "data/sample.parquet", "output": str(tmp_path / "run1")}
    r1 = run_training_pipeline(cfg)
    cfg2 = {**cfg, "output": str(tmp_path / "run2")}
    r2 = run_training_pipeline(cfg2)
    assert r1["status"] == "success" and (tmp_path / "run1" / "model.joblib").exists()
    assert abs(r1["metrics"]["f1_weighted"] - r2["metrics"]["f1_weighted"]) < 0.001
```

## Best Practices

1. **Test data first**—catch schema drift, nulls, and leakage before spending GPU-hours.
2. **Pair aggregate metrics with behavioral and slice tests**—overall F1 hides subgroup regressions.
3. **Warm up and measure p95 latency with `time.perf_counter()`** across ≥100 iterations.
4. **Enforce strict holdout separation**—never tune or gate on training data.
5. **Test serving endpoints, not just pickled objects**, and use synthetic data for edge cases (NaN, extremes, unseen categories).
6. **Verify pipeline idempotency** and artifact existence/schemas against `skills/ml-cicd/references/ARTIFACT_CONTRACT.md`.
7. **Track test metrics over time** and verify tests actually fail when fed broken models/data.

## Scripts

- `scripts/test_model.py` — Pytest-based model unit, behavioral, quality-gate, and warmed-up latency test suite.
- `scripts/test_data_pipeline.py` — Data quality, schema, and pipeline integration test suite.

## References

- [references/REFERENCE.md](references/REFERENCE.md) — Testing strategies by model type, Great Expectations/Pandera patterns, CheckList behavioral templates, regression and shadow deployment testing, CI/CD gate wiring, and pre-deploy checklist.

## Related Skills

- **`model-training`** — Produces candidate models and metrics validated by these suites.
- **`data-pipelines`** — Data contracts and quality gates enforced during ingestion.
- **`ml-cicd`** — Wires these tests as blocking PR/promotion pipeline gates.
- **`model-monitoring`** — Post-deploy live verification and drift checks.
- **`llm-evaluation`** — Evaluation metrics, RAGAS, and LLM-as-judge suites for LLM apps.
