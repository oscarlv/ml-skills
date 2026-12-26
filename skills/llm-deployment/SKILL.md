---
name: llm-deployment
description: >
  Deploy and serve large language models in production with vLLM, TGI, Ollama, llama.cpp, TensorRT-LLM,
  quantization (AWQ, FP8, GPTQ, GGUF), SSE streaming, Kubernetes GPU manifests, and SageMaker LMI endpoints.
  Use when serving LLMs, sizing GPU memory/KV cache, optimizing throughput/latency, or troubleshooting
  LLM endpoints; for classical ML serving use model-serving.
---

# LLM Deployment

Serving LLMs efficiently requires specialized infrastructure — continuous batching, PagedAttention
KV-cache management, quantization, streaming, and tensor parallelism — distinct from traditional
stateless model serving.

## When to Use

- Deploying an open-weight or fine-tuned LLM to GPU or local hardware
- Choosing a serving engine (vLLM, TGI, Ollama, llama.cpp, TensorRT-LLM) or managed endpoint (Bedrock, SageMaker LMI)
- Quantizing weights to reduce VRAM and increase throughput
- Streaming token responses behind a FastAPI gateway
- Configuring Kubernetes GPU deployments and health probes

## Serving Engine Quick Reference

| Engine | Best For | Quantization | OpenAI API | Multi-GPU | Production |
|---|---|---|---|---|---|
| **vLLM** | Default production GPU serving | AWQ, GPTQ, FP8 | Yes | Tensor / Pipeline | Yes |
| **TGI** | Hugging Face ecosystem workflows | AWQ, GPTQ, BnB | Partial (Messages) | Tensor | Yes |
| **Ollama** | Local dev & prototyping | GGUF | Yes | Layer split | Dev / small |
| **llama.cpp** | CPU, edge, Apple Silicon | GGUF | Yes (server) | Layer/row split | Dev / edge |
| **TensorRT-LLM** | Peak NVIDIA throughput | FP8, INT8, INT4 | Via Triton | Tensor / Pipeline | Yes |

## 1. vLLM Serving (Recommended for Production)

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="meta-llama/Llama-3.1-8B-Instruct",
    tensor_parallel_size=1,
    gpu_memory_utilization=0.9,
    max_model_len=4096,
    quantization="awq",  # optional
)
params = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=512)
outputs = llm.generate(["What is MLOps?"], params)
print(outputs[0].outputs[0].text)
```

```bash
# OpenAI-compatible HTTP server (prefix caching enabled by default in V1)
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.9 \
    --max-model-len 4096 \
    --port 8000

curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "messages": [{"role": "user", "content": "What is MLOps?"}],
        "temperature": 0.7,
        "max_tokens": 512
    }'
```

## 2. Text Generation Inference (TGI)

```bash
docker run --gpus all -p 8080:80 \
    -v /data/models:/data \
    ghcr.io/huggingface/text-generation-inference:latest \
    --model-id meta-llama/Llama-3.1-8B-Instruct \
    --quantize awq \
    --max-input-tokens 2048 \
    --max-total-tokens 4096 \
    --max-batch-prefill-tokens 4096
```

```python
from huggingface_hub import InferenceClient

client = InferenceClient("http://localhost:8080")
for token in client.text_generation("What is MLOps?", max_new_tokens=512, temperature=0.7, stream=True):
    print(token, end="", flush=True)
```

## 3. Ollama (Local Development)

```bash
ollama serve &
ollama pull qwen3:8b

curl http://localhost:11434/api/chat -d '{
    "model": "qwen3:8b",
    "messages": [{"role": "user", "content": "What is MLOps?"}],
    "stream": false
}'
```

```python
import ollama

response = ollama.chat(model="qwen3:8b", messages=[{"role": "user", "content": "What is MLOps?"}])
print(response["message"]["content"])
```

## 4. Quantization

AutoAWQ is deprecated; use `llmcompressor` (vLLM's supported path) for W4A16/FP8 quantization,
and `llama.cpp` for GGUF:

```python
# pip install llmcompressor
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

recipe = QuantizationModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])
oneshot(model=model_path, recipe=recipe, output_dir="model-w4a16")

# GGUF for llama.cpp / Ollama (two steps: convert to f16, then quantize)
# python convert_hf_to_gguf.py model_path --outtype f16 --outfile model-f16.gguf
# llama-quantize model-f16.gguf model-Q4_K_M.gguf Q4_K_M
```

| Method | Bits | Quality Loss | Memory | Best For |
|---|---|---|---|---|
| **FP16** | 16 | None | 1.0× | Baseline / maximum quality |
| **FP8 (E4M3)** | 8 | ~Negligible | 0.5× | H100 / Ada production serving |
| **INT8** | 8 | Minimal | 0.5× | Older GPUs, balanced speed/quality |
| **AWQ / W4A16** | 4 | Very low | 0.25× | Memory-bound GPU serving (vLLM/TGI) |
| **GPTQ** | 4 | Low | 0.25× | General 4-bit GPU serving |
| **GGUF Q4_K_M** | 4 | Low | 0.25× | Ollama / llama.cpp / CPU & Apple Silicon |

## 5. Docker & Kubernetes

The `vllm/vllm-openai` base image `ENTRYPOINT` already starts the OpenAI API server. Exec-form
`CMD` does not expand environment variables, so pass literal flags:

```dockerfile
FROM vllm/vllm-openai:latest

CMD ["--model", "meta-llama/Llama-3.1-8B-Instruct", \
     "--tensor-parallel-size", "1", \
     "--max-model-len", "4096", \
     "--port", "8000"]
```

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: llm-server
spec:
  replicas: 2
  selector:
    matchLabels:
      app: llm-server
  template:
    metadata:
      labels:
        app: llm-server
    spec:
      containers:
        - name: vllm
          image: llm-server:latest
          ports:
            - containerPort: 8000
          resources:
            limits:
              nvidia.com/gpu: 1
              memory: "32Gi"
            requests:
              nvidia.com/gpu: 1
              memory: "24Gi"
          readinessProbe:
            httpGet:
              path: /health
              port: 8000
            initialDelaySeconds: 120  # allow weight loading
            periodSeconds: 10
```

## 6. SSE Streaming Gateway

Keep the API gateway separate from the inference server to enforce auth, rate limits, and
guardrails independently of GPU pods.

```python
import json
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel

app = FastAPI()
client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="unused")

class ChatRequest(BaseModel):
    message: str

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    async def generate():
        stream = await client.chat.completions.create(
            model="meta-llama/Llama-3.1-8B-Instruct",
            messages=[{"role": "user", "content": request.message}],
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield f"data: {json.dumps({'content': delta})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")
```

## 7. SageMaker LMI Endpoints (DJL + vLLM)

Lessons from live SageMaker LMI/vLLM deployments (verified 2026-07, `us-east-1`). A bad config
costs 30-60 minutes of waiting and billing, so validate before calling `create-endpoint`:

- **Ship `serving.properties` at the tarball root.** Env-var-only config causes DJL to scan the
  tarball root for engine detection; if weights live in a subdirectory (e.g., `merged/`),
  registration fails with `Failed to detect engine of the model: /opt/ml/model` and restart-loops
  even though vLLM itself initializes cleanly.

  ```properties
  engine=Python
  option.model_id=/opt/ml/model/merged
  option.rolling_batch=vllm
  option.dtype=fp16
  option.max_model_len=14336
  option.gpu_memory_utilization=0.9
  option.max_rolling_batch_size=8
  ```

- **Avoid incompatible env vars.** Do not set `SERVING_LOAD_MODELS` (local-serving only; makes
  DJL treat the literal string as a model URL). On `lmi15` vLLM-native images, never set
  `OPTION_ROLLING_BATCH=disable` — it routes to the legacy HF handler and crashes at init
  (`'list' object has no attribute 'keys'`). Use `option.rolling_batch=vllm`.
- **`Creating` endpoints cannot be deleted or updated.** Calling delete/update returns
  `ValidationException: Cannot update in-progress endpoint`. Smoke-test configs first, and record
  the endpoint name and teardown command to S3 *before* `create-endpoint`.
- **Watch train/serve `transformers` skew.** Training with `transformers 5.x` writes
  `tokenizer_config.json` fields (e.g., `extra_special_tokens` as a list) that older serving
  containers crash on inside `AutoTokenizer.from_pretrained`. Match major versions or
  post-process `tokenizer_config.json`.
- **Use streaming for long generations.** Synchronous `InvokeEndpoint` has a hard 60s wall-clock
  timeout. Use `invoke_endpoint_with_response_stream` (inactivity-bounded, no wall-clock cap)
  and budget `max_new_tokens = max_model_len - prompt_tokens`.
- **Scope teardown strictly by name prefix.** Least-privilege roles often allow
  `CreateModel`/`DeleteEndpoint` but not `DeleteModel`/`List*` — track created resource names
  explicitly rather than running broad delete scripts.

## Best Practices

1. **Default to vLLM** for production GPU serving (PagedAttention, continuous batching, prefix caching).
2. **Match quantization to hardware** — FP8 on H100/Ada, AWQ/W4A16 on memory-bound GPUs, GGUF for CPU/edge.
3. **Right-size `max_model_len`** — oversized limits waste KV-cache VRAM and reduce concurrency.
4. **Always stream responses** in interactive apps to cut perceived time-to-first-token (TTFT).
5. **Autoscale on queue depth / GPU utilization**, never CPU usage.
6. **Pre-download weights or mount fast storage** — keep cold-start readiness probes realistic (120-300s).
7. **Benchmark with realistic prompt/output lengths** before committing to instance types or replicas.
8. **Separate API gateway from GPU workers** for auth, rate limiting, and zero-downtime policy updates.

## Scripts

- [scripts/deploy_vllm.py](scripts/deploy_vllm.py) — Launch vLLM servers, generate Docker Compose / Kubernetes manifests, run health checks, and benchmark endpoints.
- [scripts/benchmark_inference.py](scripts/benchmark_inference.py) — Multi-backend inference benchmarking (vLLM, TGI, Ollama, OpenAI-compatible) reporting latency percentiles and throughput.

## References

- [references/REFERENCE.md](references/REFERENCE.md) — Engine comparison matrix, GPU VRAM sizing tables, KV-cache math, Kubernetes patterns, self-hosted vs API cost break-even, Amazon Bedrock Converse API & inference profiles, and SageMaker LMI failure-mode table.

## Related Skills

- **Upstream:** `llm-evaluation` (candidate passes quality/safety gates before shipping)
- **Downstream:** `llm-guardrails` (wrap the live endpoint) · `observability` (TTFT, TPS, token/cost metrics) · `llm-agents` (application layer calling the endpoint)
- **See also:** `model-serving` (general ML serving patterns) · `cost-optimization` (self-hosted vs managed API break-even)
