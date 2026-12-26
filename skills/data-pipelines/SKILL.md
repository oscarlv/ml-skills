---
name: data-pipelines
description: >
  Build reliable data ingestion and validation pipelines for ML workflows. Covers batch and streaming ingestion
  (Parquet, CSV, Avro, PostgreSQL, Kafka), incremental watermarks, Delta Lake and Iceberg, DVC/LakeFS versioning,
  retries and dead letter queues, plus Great Expectations 1.x, Pandera 0.20+, data profiling, YAML data contracts,
  schema evolution checks, and CI/CD data gates. Use when connecting ML systems to data sources, building lake
  ingestion, versioning datasets, enforcing data contracts, or gating pipelines on data quality; for pytest
  model/behavioral test suites use `ml-testing`, and for git-triggered CI/CD workflows use `ml-cicd`.
---

# Data Pipelines: Ingestion & Validation

Reliably ingest, version, and validate ML data from raw sources through quality gates before feature engineering or training.

## When to Use

- Building batch, incremental, or streaming (Kafka) ingestion into Parquet or data lakes
- Versioning training datasets with DVC or LakeFS
- Enforcing data contracts and schema checks at pipeline boundaries
- Profiling datasets before training or automating data tests in CI/CD
- Debugging upstream schema breaks, duplicates, staleness, or bad rows

## Architecture

```
Batch:     Source -> Extract -> Validate/Contract -> Transform -> Partition & Load -> Version
                                       |
                                       v
                               Dead Letter Queue

Streaming: Source -> Kafka -> Deserialize -> Validate -> Micro-batch Sink -> Commit Offset
```

## 1. Batch & Incremental Ingestion

```python
import fastavro
import pandas as pd
import pyarrow.parquet as pq
from sqlalchemy import create_engine, text

# File formats (prefer Parquet for ML: columnar, compressed, typed)
df_csv = pd.read_csv("data.csv", dtype={"id": int, "value": float})
df_pq = pq.read_table("data.parquet").to_pandas()
df_jsonl = pd.read_json("data.jsonl", lines=True)
with open("data.avro", "rb") as f:
    avro_records = list(fastavro.reader(f))

engine = create_engine("postgresql://user:pass@host:5432/db")


def incremental_load(table, watermark_col, last_watermark, target_path):
    """Load rows newer than watermark. Identifiers must come from trusted config."""
    query = text(f"SELECT * FROM {table} WHERE {watermark_col} > :watermark")
    new_data = pd.read_sql(query, engine, params={"watermark": last_watermark})
    if len(new_data) > 0:
        new_data.to_parquet(
            target_path,
            partition_cols=["date"],
            engine="pyarrow",
            existing_data_behavior="overwrite_or_ignore",
        )
        save_watermark(new_data[watermark_col].max())
    return len(new_data)
```

## 2. Streaming Ingestion (Kafka)

Disable auto-commit and commit only after durable writes (at-least-once semantics paired with idempotent sinks).

```python
import json
from confluent_kafka import Consumer

consumer = Consumer({
    "bootstrap.servers": "localhost:9092",
    "group.id": "ml-feature-consumer",
    "auto.offset.reset": "earliest",
    "enable.auto.commit": False,
})
consumer.subscribe(["feature-events"])

batch, BATCH_SIZE = [], 1000
while True:
    msg = consumer.poll(timeout=1.0)
    if msg is None:
        continue
    if msg.error():
        handle_error(msg)
        continue
    batch.append(json.loads(msg.value().decode("utf-8")))
    if len(batch) >= BATCH_SIZE:
        write_batch(batch)  # idempotent upsert
        consumer.commit()
        batch.clear()
```

## 3. Data Lakes & Versioning

### Delta Lake & Apache Iceberg

```python
from delta import DeltaTable, configure_spark_with_delta_pip
from pyspark.sql import SparkSession
from pyspark.sql.functions import days

builder = (
    SparkSession.builder
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
)
spark = configure_spark_with_delta_pip(builder).getOrCreate()

# Delta Lake ACID upsert
DeltaTable.forPath(spark, "/data/lake/features").alias("t").merge(
    new_data.alias("s"), "t.id = s.id"
).whenMatchedUpdateAll().whenNotMatchedInsertAll().execute()

# Apache Iceberg
df.writeTo("catalog.db.features").using("iceberg").partitionedBy(days("timestamp")).createOrReplace()
```

### DVC & LakeFS

```bash
dvc init
dvc remote add -d storage s3://my-bucket/dvc-store
dvc add data/training_data.parquet
git add data/training_data.parquet.dvc .gitignore
git commit -m "Add training data v1" && git tag -a "data-v1.0" -m "Initial dataset"
dvc push
```

```python
import lakefs  # high-level SDK (replaces deprecated lakefs_client)

repo = lakefs.repository("ml-data")
branch = repo.branch("new-features").create(source_reference="main")
with open("data.parquet", "rb") as f:
    branch.object("features/v2/data.parquet").upload(data=f.read(), mode="wb")
branch.commit(message="Add new features")
branch.merge_into(repo.branch("main"))
```

### Formats, Compression & Partitioning

| Format | Compression | Splittable | Schema | Best For |
|--------|-------------|------------|--------|----------|
| Parquet | Snappy / ZSTD | Yes | Embedded | Analytics, ML training/features |
| Avro | Deflate / Snappy | Yes | Embedded | Streaming, schema evolution |
| ORC | ZLIB / Snappy | Yes | Embedded | Hive workloads |
| CSV+GZIP | GZIP | No | External | Simple interchange |

| Partition Strategy | Best For | Example |
|--------------------|----------|---------|
| Date-based | Time-series ML | `partition_cols=["year", "month"]` |
| Hash-based | Skewed keys | `hash(id) % N` |
| Composite | Multi-filter queries | `partition_cols=["region", "date"]` |

## 4. Retries & Dead Letter Queues

```python
from tenacity import retry, retry_if_not_exception_type, stop_after_attempt, wait_exponential


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=60),
    retry=retry_if_not_exception_type(ValidationError),  # don't retry deterministic validation failures
)
def ingest_with_retry(source_config):
    data = extract(source_config)
    try:
        validated = validate(data)
    except ValidationError as exc:
        send_to_dead_letter_queue(data, error=str(exc))
        raise
    load(validated, target_config)
```

## 5. Data Validation & Profiling

### Quality Dimensions

| Dimension | Check Example |
|-----------|---------------|
| Completeness | `null_count(col) == 0` |
| Uniqueness | `unique_count(id) == row_count` |
| Consistency | `min(age) >= 0` |
| Accuracy | `mean(price)` within expected range |
| Timeliness | `max(timestamp) > now() - 1h` |
| Validity | `col IN ('A', 'B', 'C')` |

### Great Expectations 1.x

```python
import great_expectations as gx

context = gx.get_context()
ds = context.data_sources.add_pandas("my_datasource")
asset = ds.add_dataframe_asset("my_asset")
batch = asset.add_batch_definition_whole_dataframe("my_batch").get_batch(
    batch_parameters={"dataframe": df}
)

suite = context.suites.add(gx.ExpectationSuite(name="feature_quality"))
suite.add_expectation(gx.expectations.ExpectColumnValuesToNotBeNull(column="user_id"))
suite.add_expectation(gx.expectations.ExpectColumnValuesToBeBetween(column="age", min_value=0, max_value=150))
suite.add_expectation(gx.expectations.ExpectColumnValuesToBeUnique(column="user_id"))
suite.add_expectation(gx.expectations.ExpectTableRowCountToBeBetween(min_value=1000, max_value=10_000_000))

results = batch.validate(suite)
if not results.success:
    for r in results.results:
        if not r.success:
            print(f"FAILED: {r.expectation_config}")
```

### Pandera 0.20+ & Profiling

```python
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema
import whylogs as why
from ydata_profiling import ProfileReport

schema = DataFrameSchema({
    "user_id": Column(int, Check.gt(0), unique=True, nullable=False),
    "age": Column(int, Check.in_range(0, 150), nullable=False),
    "income": Column(float, Check.gt(0), nullable=True),
    "category": Column(str, Check.isin(["A", "B", "C"]), nullable=False),
    "score": Column(float, Check.in_range(0.0, 1.0)),
    "created_at": Column(pa.DateTime, nullable=False),
}, coerce=True)

validated_df = schema.validate(df, lazy=True)  # collects all failures


@pa.check_input(schema)
def train_model(df):
    pass


# Lightweight stats profile vs full HTML report
summary = why.log(df).profile().view().to_pandas()
ProfileReport(df, title="Training Data Profile", minimal=True).to_file("data_profile.html")
```

## 6. Data Contracts & Schema Evolution

> **Schema note:** The inline YAML below nests fields under `contract:` (matching `enforce_contract()`), whereas `scripts/data_contract.py` expects flat top-level keys (`name`, `version`, `owner`, `columns`, `volume_min_rows`). Generate starter contracts for the CLI with `python scripts/data_contract.py --action generate`.

```yaml
# data_contract.yaml
contract:
  name: user_features_v2
  owner: ml-team
  sla: {freshness: 1h, completeness: 99.5%, row_count_min: 100000}
  schema:
    columns:
      - {name: user_id, type: integer, nullable: false, unique: true}
      - {name: age, type: integer, nullable: false, checks: [{min: 0}, {max: 150}]}
      - {name: lifetime_value, type: float, nullable: true, checks: [{min: 0.0}]}
  quality_rules:
    - "duplicate_ratio < 0.001"
    - "null_ratio(income) < 0.05"
    - "mean(age) BETWEEN 25 AND 55"
```

```python
import pyarrow as pa
import yaml


def enforce_contract(df, contract_path):
    with open(contract_path) as f:
        contract = yaml.safe_load(f)["contract"]
    violations = []
    min_rows = contract.get("sla", {}).get("row_count_min")
    if min_rows and len(df) < min_rows:
        violations.append(f"Row count {len(df)} < min {min_rows}")
    for spec in contract["schema"]["columns"]:
        col = spec["name"]
        if col not in df.columns:
            violations.append(f"Missing column: {col}")
        elif not spec.get("nullable", True) and df[col].isnull().any():
            violations.append(f"Nulls in non-nullable column: {col}")
    return violations


def check_breaking_schema_changes(current_schema: pa.Schema, new_schema: pa.Schema):
    cur = {f.name: f for f in current_schema}
    new = {f.name: f for f in new_schema}
    breaking = []
    for name, field in cur.items():
        if name not in new:
            breaking.append(f"Removed column: {name}")
        elif field.type != new[name].type:
            breaking.append(f"Type changed for {name}: {field.type} -> {new[name].type}")
    for name, field in new.items():
        if name not in cur and not field.nullable:
            breaking.append(f"New non-nullable column: {name}")
    return breaking

# Merge backward-compatible schemas
merged = pa.unify_schemas([schema_v1, schema_v2])
```

## 7. CI/CD Data Quality Tests

```python
# tests/test_data_quality.py
import pandas as pd
import pytest


@pytest.fixture
def training_data():
    return pd.read_parquet("data/training.parquet")


def test_required_invariants(training_data):
    assert training_data["target"].isnull().sum() == 0
    assert training_data["age"].between(0, 150).all()
    assert training_data["user_id"].is_unique
    max_ts = training_data["updated_at"].max()
    assert (pd.Timestamp.now() - max_ts).total_seconds() < 3600
```

## Best Practices

1. **Default to Parquet (Snappy/ZSTD)** and store all timestamps in UTC.
2. **Validate at ingestion, not right before training** — route bad batches to a dead letter queue.
3. **Make writes idempotent** (upsert/merge) and disable Kafka auto-commit until sinks succeed.
4. **Enforce versioned YAML data contracts** between producer and ML teams.
5. **Version datasets with DVC or LakeFS** and record lineage (source, count, schema version).
6. **Gate breaking schema changes** (dropped columns, type changes, new non-nullable fields) in CI.
7. **Handle edge cases explicitly**: empty datasets, late-arriving data, UTF-8 encoding, null conventions.

## Scripts

- `scripts/ingest_batch.py` — Batch ingestion from files and databases
- `scripts/ingest_streaming.py` — Kafka streaming ingestion with checkpointing
- `scripts/validate_data.py` — Dependency-light pandas quality checks, profiling, and YAML schema validation
- `scripts/data_contract.py` — Data contract validation, inference, and v1/v2 comparison

## References

- [references/REFERENCE.md](references/REFERENCE.md) — Ingestion tool comparison (Airbyte, Meltano, dlt, NiFi), format/compression benchmarks, database/cloud connectors, and exactly-once patterns
- [references/data-validation.md](references/data-validation.md) — GX 1.x checkpoints, Pandera class-based schemas, Airflow/Prefect operator integrations, and validation pitfalls

## Related Skills

- **Downstream:** `features` (validated data feeding transforms and online/offline feature stores), `model-training`
- **See also:** `ml-pipelines` (scheduling/retries), `ml-testing` (CI data gates), `ml-security` (PII redaction at entry), `model-monitoring` (production drift checks)
