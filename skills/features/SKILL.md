---
name: features
description: >
  Design feature engineering pipelines and manage ML feature stores. Covers numerical scaling, categorical encoding,
  text and time-series features, imputation, feature selection (mutual info, RFE, L1, SHAP), sklearn Pipelines and
  ColumnTransformer, PCA/UMAP, plus Feast setup, online/offline stores, point-in-time joins, materialization,
  freshness checks, streaming PushSource updates, and feature registries. Use when transforming raw data into model
  features, preventing leakage or train/serve skew, or serving shared features across models.
---

# Feature Engineering & Feature Stores

Transform validated raw data into leak-free, reproducible features and serve them consistently across offline training and low-latency online inference.

## When to Use

- Building reproducible feature pipelines with scikit-learn `Pipeline` and `ColumnTransformer`
- Engineering numerical, categorical, text, or time-series features and selecting the highest-signal subset
- Setting up shared feature infrastructure (Feast) across multiple models/teams
- Preventing training/serving skew and temporal data leakage via point-in-time joins
- Materializing batch or streaming features and monitoring freshness

## Architecture

```
Raw Data -> Feature Engineering (sklearn Pipeline / ColumnTransformer)
                 |
                 v
           Feature Registry (schemas, metadata, lineage)
            ├── Offline Store (Parquet / BigQuery / Redshift) ──> Point-in-time training sets
            └── Online Store  (Redis / DynamoDB / Postgres)   ──> Low-latency serving (<10ms)
```

## 1. Feature Transformations

### Numerical Scaling

| Method | Use When |
|--------|----------|
| `StandardScaler` | Default for linear models, SVMs |
| `MinMaxScaler` | Neural networks, distance-based models |
| `RobustScaler` | Heavy outliers (uses median/IQR) |
| `PowerTransformer` | Skewed distributions (Yeo-Johnson / Box-Cox) |
| `QuantileTransformer` | Need uniform or normal output |
| `np.log1p` | Right-skewed positive features (income, counts) |

### Categorical, Text, Imputation & Dimensionality Reduction

```python
from category_encoders import BinaryEncoder, HashingEncoder
from sklearn.decomposition import PCA
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder
from sentence_transformers import SentenceTransformer
from umap import UMAP

# Categorical (use sklearn >= 1.3 TargetEncoder for built-in CV leakage protection)
ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
ord_enc = OrdinalEncoder(categories=[["small", "medium", "large"]])
tgt_enc = TargetEncoder(smooth="auto")  # high cardinality
bin_enc = BinaryEncoder(cols=["zip_code"])
hash_enc = HashingEncoder(n_components=8, cols=["url"])

# Text
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
embeddings = SentenceTransformer("all-MiniLM-L6-v2").encode(texts)

# Imputation
med_imp = SimpleImputer(strategy="median")
knn_imp = KNNImputer(n_neighbors=5, weights="distance")
mice_imp = IterativeImputer(max_iter=10, random_state=42)

# Dimensionality reduction
pca = PCA(n_components=0.95)
umap = UMAP(n_components=50, n_neighbors=15, min_dist=0.1)
```

### Time-Series Features

```python
import numpy as np


def create_time_features(df, date_col="date", target_col="value"):
    df = df.sort_values(date_col).copy()
    for lag in [1, 7, 14, 28]:
        df[f"lag_{lag}"] = df[target_col].shift(lag)
    for w in [7, 14, 30]:
        df[f"rolling_mean_{w}"] = df[target_col].rolling(w).mean()
        df[f"rolling_std_{w}"] = df[target_col].rolling(w).std()
    df["expanding_mean"] = df[target_col].expanding().mean()
    df["day_of_week"] = df[date_col].dt.dayofweek
    df["month"] = df[date_col].dt.month
    df["is_weekend"] = df[date_col].dt.dayofweek.isin([5, 6]).astype(int)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df
```

## 2. Feature Selection

```python
import numpy as np
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectKBest, mutual_info_classif
from sklearn.linear_model import LassoCV

# Filter: mutual information
mi = SelectKBest(mutual_info_classif, k=20).fit(X, y)
mi_cols = X.columns[mi.get_support()]

# Wrapper: RFE
rfe = RFE(RandomForestClassifier(n_estimators=100), n_features_to_select=20, step=5).fit(X, y)
rfe_cols = X.columns[rfe.support_]

# Embedded: L1
lasso = LassoCV(cv=5).fit(X, y)
l1_cols = X.columns[lasso.coef_ != 0]

# SHAP importance (classifiers return 3-D in SHAP >= 0.45)
model = RandomForestClassifier(n_estimators=100).fit(X, y)
sv = np.asarray(shap.TreeExplainer(model).shap_values(X))
importance = np.abs(sv).mean(axis=(0, 2)) if sv.ndim == 3 else np.abs(sv).mean(axis=0)
top_cols = X.columns[np.argsort(importance)[-20:]]
```

## 3. Production Pipeline (`ColumnTransformer`)

```python
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), ["age", "income", "score"]),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]), ["category", "region"]),
    ("text", TfidfVectorizer(max_features=1000), "description"),
])

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier()),
])
pipeline.fit(X_train, y_train)
joblib.dump(pipeline, "feature_pipeline.joblib")
```

## 4. Feast Feature Store

```bash
pip install 'feast[redis]'
feast init my_feature_store
```

```yaml
# feature_repo/feature_store.yaml
project: my_project
provider: local
registry: data/registry.db
online_store:
  type: redis
  connection_string: localhost:6379
offline_store:
  type: file  # or bigquery, redshift, snowflake
entity_key_serialization_version: 3
```

```python
# feature_repo/entities.py & features.py
from datetime import timedelta
from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float64, Int64, String

user = Entity(
    name="user",
    join_keys=["user_id"],  # value_type=ValueType.* is deprecated in Feast
    description="Unique user ID",
)

user_source = FileSource(
    path="data/user_features.parquet",
    timestamp_field="event_timestamp",
)

user_features = FeatureView(
    name="user_features",
    entities=[user],
    ttl=timedelta(days=1),
    schema=[
        Field(name="age", dtype=Int64),
        Field(name="lifetime_value", dtype=Float64),
        Field(name="account_type", dtype=String),
        Field(name="login_count_7d", dtype=Int64),
    ],
    source=user_source,  # FileSource, BigQuerySource, PushSource, etc.
    online=True,
    tags={"team": "ml-platform", "version": "v2"},
)
```

### Materialize, Point-in-Time Join & Serve

```python
from datetime import datetime, timedelta
import pandas as pd
from feast import FeatureStore

store = FeatureStore(repo_path="feature_repo")  # run `feast apply` first

# Batch / incremental materialization into online store
store.materialize(start_date=datetime.now() - timedelta(days=7), end_date=datetime.now())
store.materialize_incremental(end_date=datetime.now())

# Offline training retrieval (point-in-time correct — prevents future leakage)
entity_df = pd.DataFrame({
    "user_id": [1, 2, 3],
    "event_timestamp": [datetime(2024, 1, 15)] * 3,
    "target": [0, 1, 0],
})
train_df = store.get_historical_features(
    entity_df=entity_df,
    features=[
        "user_features:age",
        "user_features:lifetime_value",
        "user_features:account_type",
    ],
).to_df()

# Feed point-in-time store output into the §3 ColumnTransformer pipeline (assuming matching column names)
X_train = train_df[["age", "lifetime_value", "account_type"]]
y_train = train_df["target"]
pipeline.fit(X_train, y_train)  # fits imputers/scalers/encoders on train split only

# Low-latency online serving (reuse the exact fitted preprocessor artifact)
online = store.get_online_features(
    features=[
        "user_features:age",
        "user_features:lifetime_value",
        "user_features:account_type",
    ],
    entity_rows=[{"user_id": 1}, {"user_id": 2}],
).to_dict()
```

```
Timeline:  Feature t=1 -> Feature t=5 -> Training Event t=7 -> Feature t=10
Join rule: Use Feature t=5 (latest before t=7); never t=10 (future leakage).
```

### Freshness Check, Catalog & Streaming Push

```python
import json
from datetime import datetime, timezone
import pandas as pd
from confluent_kafka import Consumer


def check_feature_freshness(store, view_name, max_staleness_hours=24):
    fv = store.get_feature_view(view_name)
    # materialization_intervals tracks actual runs (not definition apply time)
    if not fv.materialization_intervals:
        return {"feature_view": view_name, "is_fresh": False, "detail": "never materialized"}
    last_ts = fv.materialization_intervals[-1][1]
    staleness_h = (datetime.now(timezone.utc) - last_ts).total_seconds() / 3600
    return {
        "feature_view": view_name,
        "last_materialized": last_ts.isoformat(),
        "staleness_hours": round(staleness_h, 1),
        "is_fresh": staleness_h < max_staleness_hours,
    }


def list_feature_catalog(store):
    return pd.DataFrame([
        {
            "feature_view": fv.name,
            "feature_name": field.name,
            "dtype": str(field.dtype),
            "entities": [e.name for e in fv.entities],
            "ttl": str(fv.ttl),
            "online": fv.online,
            "tags": fv.tags,
        }
        for fv in store.list_feature_views()
        for field in fv.schema
    ])


# Requires a FeatureView backed by a PushSource (real-time ingestion source applied via `feast apply`):
#   push_source = PushSource(name="user_push_source", batch_source=user_source)
def stream_to_feast(store, topic, push_source_name="user_push_source"):
    consumer = Consumer({"bootstrap.servers": "localhost:9092", "group.id": "feature-ingestion"})
    consumer.subscribe([topic])
    while True:
        msg = consumer.poll(1.0)
        if msg is None:
            continue
        rec = json.loads(msg.value())
        df = pd.DataFrame([{
            **rec["entity_key"],
            **rec["features"],
            "event_timestamp": datetime.fromisoformat(rec["timestamp"]),
        }])
        store.push(push_source_name=push_source_name, df=df)
```

## Best Practices

1. **Fit transformers inside sklearn `Pipeline`s on train splits only** to prevent leakage and train/serve skew.
2. **Use `handle_unknown="ignore"`** on categorical encoders and cross-validated target encoding.
3. **Always use point-in-time joins** for historical training datasets.
4. **Separate online and offline stores** and set TTLs matching business staleness budgets.
5. **Monitor materialization lag** using `materialization_intervals`, not definition timestamps.
6. **Version feature pipelines and views** when making breaking changes and tag them with owner/team.
7. **Start simple** (imputation + scaling + baseline features) before automated DFS/tsfresh expansion.

## Scripts

- `scripts/transform_features.py` — Configurable feature transformation pipeline (fit/transform state)
- `scripts/select_features.py` — Multi-method feature selection (filter, wrapper, embedded)
- `scripts/feast_setup.py` — Feast initialization, apply, materialize, and online/historical retrieval
- `scripts/feature_registry.py` — Lightweight JSON-backed feature catalog and lineage CLI

## References

- [references/REFERENCE.md](references/REFERENCE.md) — `ColumnTransformer` patterns, transformation cheat sheet, imputation comparison, Featuretools/tsfresh, and anti-patterns
- [references/feature-store.md](references/feature-store.md) — Feature store comparison (Feast, Hopsworks, Tecton, SageMaker Feature Store), dual-write reconciliation, and serving/training integration

## Related Skills

- **Upstream:** `data-pipelines` (validated batch/streaming inputs)
- **Downstream:** `model-training` (point-in-time feature matrices), `model-serving` (low-latency online lookups)
- **See also:** `ml-pipelines` (materialization scheduling), `model-monitoring` (production feature drift)
