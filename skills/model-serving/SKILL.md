---
name: model-serving
description: >
  Deploy and serve traditional ML models in production via REST/gRPC APIs or batch inference. Covers FastAPI,
  BentoML 1.2+, Triton, ONNX Runtime, quantization, TensorRT, request batching, Docker containerization,
  Kubernetes/KServe autoscaling, and blue-green/canary/shadow/A-B rollout patterns. Use when building non-LLM
  inference APIs, optimizing tabular/vision/audio serving latency, or running batch scoring pipelines; for LLM
  serving stacks (vLLM, SGLang, Ollama), use `llm-deployment`.
---

# Model Serving

Expose trained traditional ML models as reliable, low-latency online APIs or scalable batch scoring jobs. For LLM-specific serving (vLLM, SGLang, KV-cache, speculative decoding), use `llm-deployment`.

## When to Use

- Exposing a trained sklearn, XGBoost, PyTorch, or ONNX model as a production API
- Running chunked batch inference over large Parquet datasets
- Optimizing inference latency/throughput with ONNX Runtime, quantization, or TensorRT
- Containerizing models with Docker and deploying to Kubernetes with HPA
- Rolling out model versions via canary, blue-green, shadow, or A/B deployments

## 1. FastAPI Model Server

Use `def` (not `async def`) for blocking `model.predict()` calls so FastAPI runs them in its threadpool instead of blocking the event loop.

```python
import time
from typing import List, Optional

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import Counter, Histogram, CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

app = FastAPI(title="ML Model Server", version="1.0")
model = joblib.load("model.joblib")

PREDICTION_COUNT = Counter("predictions_total", "Total predictions", ["status"])
PREDICTION_LATENCY = Histogram("prediction_latency_seconds", "Prediction latency")


class PredictionRequest(BaseModel):
    features: List[float] = Field(..., min_length=1)


class PredictionResponse(BaseModel):
    prediction: float
    probability: Optional[List[float]] = None
    model_version: str = "v1.0"
    latency_ms: float


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    start = time.time()
    try:
        X = np.array(request.features).reshape(1, -1)
        prediction = float(model.predict(X)[0])
        probability = (
            model.predict_proba(X)[0].tolist()
            if hasattr(model, "predict_proba")
            else None
        )
        latency = (time.time() - start) * 1000
        PREDICTION_COUNT.labels(status="success").inc()
        PREDICTION_LATENCY.observe(latency / 1000)
        return PredictionResponse(
            prediction=prediction,
            probability=probability,
            latency_ms=round(latency, 2),
        )
    except Exception as exc:
        PREDICTION_COUNT.labels(status="error").inc()
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/health")
async def health():
    return {"status": "healthy", "model_loaded": model is not None}


@app.get("/metrics")
async def metrics():
    # Wrap bytes in Response with Prometheus content type (not JSONResponse)
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
```

## 2. BentoML 1.2+ Service

The 1.1 runner / `bentoml.io` API is deprecated; use class-based `@bentoml.service` and `@bentoml.api`.

```python
import bentoml
import numpy as np

# Save model once after training
bentoml.sklearn.save_model("my_model", model)


@bentoml.service(resources={"cpu": "2"}, traffic={"timeout": 30})
class PredictionService:
    model_ref = bentoml.models.get("my_model:latest")

    def __init__(self):
        self.model = bentoml.sklearn.load_model(self.model_ref)

    @bentoml.api
    def predict(self, input_array: np.ndarray) -> dict:
        return {"prediction": self.model.predict(input_array).tolist()}

# bentoml serve service:PredictionService
# bentoml build
# bentoml containerize prediction_service:latest
```

## 3. Chunked Batch Inference

Stream Parquet record batches so only one chunk sits in memory at a time.

```python
import joblib
import pyarrow as pa
import pyarrow.parquet as pq


def batch_predict(model_path, input_path, output_path, batch_size=10000):
    model = joblib.load(model_path)
    parquet_file = pq.ParquetFile(input_path)
    total_rows = parquet_file.metadata.num_rows

    writer, processed = None, 0
    try:
        for record_batch in parquet_file.iter_batches(batch_size=batch_size):
            chunk = record_batch.to_pandas()
            features = chunk.drop(columns=["id"], errors="ignore")
            result = chunk[["id"]].copy() if "id" in chunk.columns else chunk.iloc[:, :0].copy()
            result["prediction"] = model.predict(features)
            if hasattr(model, "predict_proba"):
                result["probability"] = model.predict_proba(features).max(axis=1)
            table = pa.Table.from_pandas(result, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(output_path, table.schema)
            writer.write_table(table)
            processed += len(chunk)
            print(f"Processed {processed}/{total_rows}")
    finally:
        if writer is not None:
            writer.close()
    print(f"Saved {processed} predictions to {output_path}")
```

## 4. Inference Optimization

```python
# ONNX Runtime (cross-platform inference)
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

session = ort.InferenceSession("model.onnx", providers=["CUDAExecutionProvider"])
input_name = session.get_inputs()[0].name
result = session.run(None, {input_name: input_data})

# Dynamic INT8 quantization (smaller footprint, faster CPU inference)
quantize_dynamic("model.onnx", "model_quantized.onnx", weight_type=QuantType.QInt8)

# NVIDIA TensorRT: compile ONNX -> TensorRT engine for max GPU throughput
# trtexec --onnx=model.onnx --saveEngine=model.plan --fp16
```

## 5. Request Batching

A single long-lived worker task avoids the arm/re-arm race that can strand queued requests.

```python
import asyncio
import numpy as np


class BatchPredictor:
    def __init__(self, model, max_batch_size=32, max_wait_ms=50):
        self.model = model
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms
        self.queue = asyncio.Queue()
        self.task = None

    async def predict(self, features):
        future = asyncio.get_running_loop().create_future()
        await self.queue.put((features, future))
        if self.task is None:
            self.task = asyncio.create_task(self._worker())
        return await future

    async def _worker(self):
        while True:
            batch = [await self.queue.get()]
            await asyncio.sleep(self.max_wait_ms / 1000)
            while not self.queue.empty() and len(batch) < self.max_batch_size:
                batch.append(self.queue.get_nowait())

            features = np.array([item[0] for item in batch])
            try:
                predictions = self.model.predict(features)
                for (_, future), pred in zip(batch, predictions):
                    future.set_result(pred)
            except Exception as exc:
                for _, future in batch:
                    future.set_exception(exc)
```

## 6. Docker & Kubernetes Deployment

```dockerfile
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY model.joblib server.py ./
EXPOSE 8000

# python:*-slim images lack curl; use stdlib urllib
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)" || exit 1

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
```

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: model-server-v2
  labels:
    app: model-server
    version: v2
spec:
  replicas: 3
  selector:
    matchLabels:
      app: model-server
      version: v2
  template:
    metadata:
      labels:
        app: model-server
        version: v2
    spec:
      containers:
        - name: model-server
          image: model-server:v2
          ports:
            - containerPort: 8000
          resources:
            requests: {cpu: "500m", memory: "1Gi"}
            limits: {cpu: "2000m", memory: "4Gi"}
          readinessProbe:
            httpGet: {path: /health, port: 8000}
            initialDelaySeconds: 10
            periodSeconds: 5
          livenessProbe:
            httpGet: {path: /health, port: 8000}
            initialDelaySeconds: 30
            periodSeconds: 10
---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: model-server-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: model-server-v2
  minReplicas: 2
  maxReplicas: 20
  metrics:
    - type: Resource
      resource:
        name: cpu
        target: {type: Utilization, averageUtilization: 70}
```

## Rollout Patterns

| Pattern | Use When | Trade-off |
|---------|----------|-----------|
| Blue-Green | Zero-downtime cutover with instant rollback | 2× infrastructure cost during switch |
| Canary | Gradual traffic ramp with metric gates | Slower rollout; needs monitoring |
| Shadow | Validate predictions on live traffic with zero user impact | No real user feedback |
| A/B Test | Compare business KPIs across model versions | Requires traffic splitting and stats power |

## Best Practices

1. **Always expose readiness and liveness probes** — prevent routing traffic before model load finishes.
2. **Validate inputs at the API boundary** with strict Pydantic schemas.
3. **Export Prometheus metrics** and track p50/p95/p99 latency, never averages alone.
4. **Set Kubernetes CPU/memory limits** to avoid OOM kills and noisy neighbors.
5. **Optimize hot paths with ONNX Runtime** and use dynamic batching for GPU workloads.
6. **Version API paths and responses** alongside model registry versions/aliases.
7. **Cache repeated identical requests** when features are deterministic and cacheable.
8. **Load test before cutover** to validate autoscaling thresholds and worker count.

## Scripts

- `scripts/serve_model.py` — FastAPI model server with Prometheus metrics and health endpoints
- `scripts/batch_inference.py` — Chunked batch prediction pipeline

## References

- [references/REFERENCE.md](references/REFERENCE.md) — Serving framework comparison (FastAPI, BentoML, Triton, KServe, SageMaker; TorchServe archived), K8s manifests, autoscaling strategies, and MLflow registry loading patterns

## Related Skills

- **Upstream:** `ml-cicd` (deployment pipelines and model packaging per `skills/ml-cicd/references/ARTIFACT_CONTRACT.md`)
- **Downstream:** `model-monitoring` (prediction logs, latency/error metrics), `observability` (tracing and explainability)
- **See also:** `features` (low-latency online feature lookups at request time), `llm-deployment` (vLLM, SGLang, Ollama, and GPU-specific LLM serving)
