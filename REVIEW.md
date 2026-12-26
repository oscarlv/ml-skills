# Skill Consolidation Review

Review of the consolidation of 28 source skills in `_source/` into 19 skills in `skills/`, covering:
1. Content loss, redundancy, and merge seams across the 8 merged skills
2. Routing overlap across all 19 YAML frontmatter descriptions
3. Outdated tool/model references, filler, and trimmable sections across the 11 kept skills

---

## Critical

Issues involving real content loss, broken code, or routing ambiguity that should be fixed before release.

### 1. Routing confusion: `observability` vs `model-monitoring`
- **Files:** `skills/model-monitoring/SKILL.md` (lines 1–10), `skills/observability/SKILL.md` (lines 1–9)
- **Quotes:**
  - `model-monitoring`: *"Monitor ML models in production and detect data, concept, and label drift. ... Use when setting up production ML monitoring, diagnosing degradation, detecting distribution shifts, configuring alerts, or triggering retraining pipelines."*
  - `observability`: *"Implement unified observability for both classic ML models and LLM applications in production. ... LLM token/cost tracking, streaming latency (TTFT, TPS, E2E), user feedback loops, and hallucination/quality alerting. Use when debugging model outputs, explaining predictions, tracing ML/LLM pipelines, auditing fairness, or monitoring LLM latency and spend."*
- **Why it fails routing:**
  1. **Asymmetric ML/LLM split:** `observability` owns *all* LLM production monitoring and LLM alerting (`llm_alerts.yaml` covering error rate, TTFT, daily cost, quality, and rate limits), whereas `model-monitoring` covers only traditional ML monitoring + drift. Because `model-monitoring` says *"Monitor ML models in production ... configuring alerts"* without a "traditional/non-LLM" qualifier, an agent asked to *"set up production monitoring and alerting for our LLM app"* can easily load `model-monitoring` and find zero LLM coverage.
  2. **Overlapping triage triggers:** *"diagnosing degradation"* (`model-monitoring`) overlaps directly with *"debugging model outputs"* and *"slice-based error ... analysis"* (`observability`).
  3. **No mutual boundary clauses:** Neither frontmatter points to the other.
- **Fix:** Qualify `model-monitoring` as traditional/tabular/classical ML monitoring, drift detection, and retraining triggers, and add mutual boundary clauses: `model-monitoring` → *"for distributed tracing, SHAP/LIME explainability, or LLM production monitoring/alerting use `observability`"*; `observability` → *"for statistical drift detection, Evidently/Whylogs profiling, Prometheus ML alerts, and retraining triggers use `model-monitoring`"*.

### 2. Routing confusion: `cost-optimization` vs `observability`, `llm-prompt-engineering`, `model-training`, and `model-serving`
- **Files:** `skills/cost-optimization/SKILL.md` (lines 1–10), `skills/observability/SKILL.md` (lines 1–9), `skills/llm-prompt-engineering/SKILL.md` (lines 1–10), `skills/model-training/SKILL.md` (lines 1–10), `skills/model-serving/SKILL.md` (lines 1–9)
- **Quotes:**
  - `cost-optimization`: *"Covers GPU selection and pricing (T4 through H200), spot/preemptible fault-tolerant training, mixed precision, gradient accumulation, model compression (quantization, pruning, distillation, ONNX Runtime), batch vs real-time serving, auto-scaling, LLM model routing, provider prompt caching, semantic caching, prompt compression, Batch APIs, and FinOps budgeting."*
  - `observability`: *"...LLM token/cost tracking ... Use when ... monitoring LLM latency and spend."*
  - `llm-prompt-engineering`: *"...token optimization/caching ... Use when ... reducing prompt tokens."*
  - `model-training`: *"...mixed precision (torch.amp) ... GPU memory optimization (gradient accumulation, gradient checkpointing)..."*
  - `model-serving`: *"...ONNX Runtime, quantization, TensorRT, request batching, ... Kubernetes/KServe autoscaling..."*
- **Why it fails routing:** `cost-optimization` has no boundary clause and overlaps on three axes:
  1. **Spend tracking vs cost reduction:** *"monitoring LLM latency and spend"* (`observability`) vs *"estimating or reducing ... LLM API spend"* (`cost-optimization`).
  2. **Prompt token reduction / caching:** Both `llm-prompt-engineering` and `cost-optimization` trigger on prompt caching and reducing prompt tokens.
  3. **Implementation levers:** Listing `mixed precision`, `gradient accumulation`, `ONNX Runtime`, `quantization`, and `auto-scaling` without a cost-focus boundary causes overlap with `model-training` and `model-serving`.
- **Fix:** Add explicit boundary sentences: `cost-optimization` owns pricing, budgeting, ROI, GPU/model tier selection, spot resilience, routing/caching/Batch API economics; instrumentation of live spend telemetry belongs to `observability`; prompt authoring belongs to `llm-prompt-engineering`; training loops and serving stacks belong to `model-training` / `model-serving`.

### 3. Routing confusion: `ml-testing` vs `data-pipelines` vs `ml-cicd` (data contracts & CI gates)
- **Files:** `skills/ml-testing/SKILL.md` (lines 1–8), `skills/data-pipelines/SKILL.md` (lines 1–9), `skills/ml-cicd/SKILL.md` (lines 1–9)
- **Quotes:**
  - `ml-testing`: *"Covers Pandera data tests ... CI quality gates ... Use when writing pytest suites for ML code, **data contracts**, or **CI/CD promotion gates**."*
  - `data-pipelines`: *"...Pandera 0.20+, data profiling, **YAML data contracts**, schema evolution checks, and **CI/CD data gates**. Use when ... **enforcing data contracts**, or **gating pipelines on data quality**."*
  - `ml-cicd`: *"Covers PR slice CI, **versioned quality gates** ... Use when building ML CI/CD pipelines, ... promoting models dev->staging->prod..."*
- **Why it fails routing:** `ml-testing` claims *"data contracts"* in its trigger line even though `skills/ml-testing/SKILL.md` contains no YAML data contract code — `data-pipelines` owns `data_contract.yaml`, `enforce_contract()`, and `scripts/data_contract.py`. Meanwhile, all three skills trigger on CI/CD gates.
- **Fix:** Remove *"data contracts"* from `ml-testing`'s trigger (route data contracts and ingestion schema gates to `data-pipelines`), and distinguish `ml-testing` (writing pytest test suites & behavioral/quality-gate assertions) from `ml-cicd` (wiring GitHub Actions/SageMaker workflows and registry promotion).

### 4. Content loss / broken class in `skills/observability/SKILL.md` (§4 `FeedbackCollector`)
- **Files:** `skills/observability/SKILL.md` (lines 369–388) vs `_source/llm-observability/SKILL.md` (lines 239–277)
- **Issue:** During the merge, `FeedbackCollector.log_interaction()` was dropped:
  ```python
  class FeedbackCollector:
      def __init__(self, storage):
          self.storage = storage

      def add_feedback(self, trace_id, rating, comment=None):
          rec = self.storage.get(trace_id)
  ```
  Without `log_interaction()`, nothing populates `self.storage` with the `{trace_id, query, response, timestamp, metadata, feedback: None}` record that `add_feedback()` and `quality_report()` assume exists.
- **Fix:** Restore `log_interaction()` on `FeedbackCollector` (and separate it from the classic-ML fairness block — see Warning #2).

### 5. Content loss in `skills/ml-pipelines/SKILL.md` (§5.1 basic MLflow logging & §6 Prometheus alerting rules)
- **Files:** `skills/ml-pipelines/SKILL.md` (lines 118–159, 185–204) vs `_source/ml-experiment-tracking/SKILL.md` (lines 34–74) & `_source/ml-pipeline-orchestration/SKILL.md` (lines 396–454)
- **Issues:**
  1. **Dropped Prometheus alert rules (§6):** `_source/ml-pipeline-orchestration/SKILL.md` §8.2 paired the `statsd_exporter` mapping with concrete Prometheus alerting rules (`PipelineFailureRate` and `PipelineRunTooSlow`). `skills/ml-pipelines/SKILL.md` §6 kept only the `statsd_exporter` mapping and dropped the alert rules entirely, even though the Quick Reference (line 214) still says *"Prometheus failure-rate and P90 duration alerts"*.
  2. **Dropped basic MLflow run logging (§5.1):** `_source/ml-experiment-tracking/SKILL.md` §1 showed standard `mlflow.log_param`, stepped `mlflow.log_metric("loss", loss_val, step=epoch)`, and `mlflow.log_artifact`. The merged §5.1 drops basic logging and jumps straight into a nested Optuna HPO loop referencing an undefined `study` object (`for trial in study.trials:`).
- **Fix:** Restore the two Prometheus alert rules in §6 and include a concise standard MLflow run example (or define the minimal trial loop cleanly) in §5.1.

### 6. Broken LangChain 1.x imports and mismatched embedding object in `skills/llm-rag/SKILL.md`
- **Files:** `skills/llm-rag/SKILL.md` (lines 73, 104–113, 125)
- **Quotes:**
  - Line 73: `from langchain_experimental.text_splitter import SemanticChunker`
  - Line 125: `from langchain.retrievers import EnsembleRetriever`
  - Lines 101–110:
    ```python
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    local_embeddings = SentenceTransformer("BAAI/bge-small-en-v1.5")
    vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings, ...)
    ```
- **Why it breaks:**
  1. `skills/llm-agents/SKILL.md` establishes `langchain>=1.0` as the repo baseline, where `langchain.retrievers` was removed (moved to `langchain_classic.retrievers`) and `langchain-experimental` is unmaintained/incompatible with LangChain 1.x.
  2. `SentenceTransformer` is not a LangChain `Embeddings` interface; swapping `embedding=local_embeddings` into `Chroma.from_documents()` raises `AttributeError: 'SentenceTransformer' object has no attribute 'embed_documents'`. Use `HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")` from `langchain_huggingface` or implement a small RRF helper without `EnsembleRetriever`.

---

## Warning

Redundancy, awkward merge seams, asymmetric descriptions, outdated tool/model references, and trimmable filler worth addressing.

### 1. Asymmetric frontmatter boundary clauses across the 10 non-LLM/merged skills
All 8 `llm-*` skills plus `model-serving` include explicit outbound boundary clauses in their YAML frontmatter, whereas none of the other 10 skills do. Specific pairs to tighten:
- **`ml-security` vs `llm-guardrails` (and `observability`):** `llm-guardrails` explicitly routes infra/supply-chain security to `ml-security`, but `ml-security`'s frontmatter omits any pointer to `llm-guardrails` (it only appears in the body at line 13). Both frontmatters trigger on PII detection (`"PII detection/anonymization"` vs `"PII detection and redaction"`) and input validation. `ml-security` also triggers on `"fairness auditing"` (no code in `SKILL.md`, only `REFERENCE.md`) while `observability` triggers on `"slice-based error and fairness analysis"` and `"auditing fairness"` (with actual code).
- **`ml-testing` vs `llm-evaluation`:** `llm-evaluation` routes classical ML tests to `ml-testing`, but `ml-testing`'s frontmatter omits the reciprocal pointer to `llm-evaluation` (only in the body at line 13).
- **`model-training` vs `llm-fine-tuning`:** `model-training` mentions `"HuggingFace Trainer"` and `"scaling training across multiple GPUs"` without routing LLM LoRA/QLoRA/DPO/distillation to `llm-fine-tuning` in its frontmatter (only in the body at line 13).
- **`ml-pipelines` vs `ml-cicd`:** Both mention building ML pipelines (`"Orchestrate end-to-end ML pipelines"` vs `"End-to-end CI/CD ... SageMaker Pipelines"`). Add a brief boundary clarifying DAG/experiment workflows (`ml-pipelines`) vs git-triggered CI/CD & registry promotion (`ml-cicd`).

### 2. Awkward merge seams in 3 merged skills
- **`skills/ml-pipelines/SKILL.md` (orchestration → tracking → orchestration sandwich):**
  - §1–§4 cover Airflow/orchestrators, §5 abruptly inserts standalone MLflow/W&B tracking without showing it wired inside a pipeline task (e.g., passing an MLflow `run_id` via XCom from `train` to `evaluate`/`register`), and §6 jumps back to Airflow `DagBag` tests and StatsD.
  - Line 43 says `TriggerDagRunOperator` is *"preserved in the examples below"*, yet it never appears in the code block; meanwhile `PythonOperator` (line 45) is imported and unused.
  - Concrete snippets for XCom push/pull, `Asset` producer/consumer DAGs, `ShortCircuitOperator`, `on_failure_callback`, and `training_with_fallback` from `_source/ml-pipeline-orchestration` were all reduced to single-line bullets in §4, creating an uneven density compared to §3.
- **`skills/observability/SKILL.md` (forced single code block in §4 + LLM-only §5):**
  - Lines 318–388 cram classic ML tabular `slice_analysis()` + `compute_fairness_metrics()` and LLM `FeedbackCollector` into one fenced Python block (`from collections import Counter ... from sklearn.metrics import ...`). They share no imports, types, or workflow and should be separate subsections.
  - §5 (`LLM Alerting Rules`, lines 390–400) is LLM-only alerting tacked onto the end of a unified ML+LLM skill, highlighting the boundary leak with `model-monitoring`.
- **`skills/features/SKILL.md` (store-only architecture diagram + disconnected halves):**
  - `## Architecture` (lines 20–25) depicts *only* the Feast Feature Store (`Feature Registry -> Offline Store / Online Store`) before §1–§3 (pure sklearn transformations/selection), and §3 (`ColumnTransformer`) is never shown connecting to §4 (`Feast` historical/online retrieval).
  - §4 dropped the `PushSource` definition comment and `Entity` deprecation note (`value_type=ValueType.* is deprecated`) from `_source/feature-store/SKILL.md`, leaving `source=user_source` undefined (line 198) and `PushSource` unexplained (line 274). Line 47 also has an unused `import numpy as np`.

### 3. Moderate content loss, bugs, and cross-skill duplication in other merged skills
- **`skills/cost-optimization/SKILL.md`:**
  - **Code imbalance:** Dropped the `SemanticCache`, `compress_prompt`, and `CostAwareLLMPipeline` code snippets from `_source/llm-cost-optimization/SKILL.md` (and `distillation_loss` + iterative pruning schedule from `_source/ml-cost-optimization/SKILL.md`), leaving §4–§6 code-heavy and §7.2–§7.3 mostly prose.
  - **Dead fields in `SpotInstanceCheckpointer` (lines 70–93):** `should_checkpoint()` was removed during trimming, leaving `self.interval` and `self.last_save` initialized/updated but never read.
  - **Resource leak in `submit_batch` (line 248):** `file=open(path, "rb")` drops the `with open(...) as fh:` context manager that existed in `_source/llm-cost-optimization/SKILL.md` (line 216).
  - **Internal model contradiction (lines 189 & 223):** Table flags `gpt-5 (legacy, EOL 2026-12-11)`, yet 34 lines later `ModelRouter.MODELS` routes `"complex"` traffic to `"gpt-5"`.
  - **Mixed precision mismatch (lines 118 & 127):** Prose states BF16 needs no loss scaling, yet the code wraps `autocast("cuda", dtype=torch.bfloat16)` in `GradScaler("cuda")` (inherited from source).
- **`skills/ml-cicd/SKILL.md`:**
  - Dropped existing-run registration (`mlflow.register_model(f"runs:/{run_id}/model", ...)` + `update_model_version`), `log_model_lineage()` code, `tf_model.save("saved_model/")` (while keeping SavedModel in the §3.1 table), and the `rollback_model()` helper from `_source/model-registry/SKILL.md`.
  - Unused import `from datetime import datetime, timezone` on line 83 (left over after stripping timestamp metadata from `generate_version`).
  - Line 231 runs `python ci/check_gates.py --config ci/gates.yaml`, but the `ci/check_gates.py` snippet in §2 (line 57) hardcodes `"ci/gates.yaml"` and accepts no CLI flags (inherited from source).
- **`skills/llm-fine-tuning/SKILL.md`:**
  - **Cross-skill duplication with `skills/llm-data/SKILL.md`:** §2 (`format_chat`, `format_alpaca`, `validate_training_data`, lines 155–188) duplicates `skills/llm-data/SKILL.md` §4 (`assess_data_quality`) and §6 (`format_for_chat`, `format_alpaca`). Consider trimming `llm-fine-tuning` §2 to a brief chat-template reminder pointing to `llm-data`.
  - **Minor compression loss:** `_source/llm-distillation/SKILL.md` §7's EventBridge → Step Functions launch-and-release pattern and Qwen3 `enable_thinking=False` template gotcha (*"only `False` changes the rendering — `True` and absent are identical"*) were slightly over-compressed on lines 324–326.
- **`skills/data-pipelines/SKILL.md`:**
  - In §4 (`ingest_with_retry`, lines 150–159), `ValidationError` sends to the DLQ and re-raises inside `@retry(stop=stop_after_attempt(3))`, causing deterministic validation failures to retry 3× and duplicate DLQ entries (inherited from source).
  - `data_contract.yaml` in §6 uses nested `contract: { sla: ..., schema: ... }` (matching inline `enforce_contract()`), which differs from the flat top-level schema expected by `scripts/data_contract.py` (`name`, `columns`, `volume_min_rows`). Worth a 1-line note so users don't pass the inline YAML directly to `scripts/data_contract.py`.

### 4. Stale skill names left in verbatim-copied `references/*.md` & inconsistent `ARTIFACT_CONTRACT.md` paths
All `references/*.md` files (except `ARTIFACT_CONTRACT.md`) were copied verbatim from `_source/`, leaving broken references to removed skill names:
- `skills/ml-pipelines/references/REFERENCE.md:2298` → *"see the **model-registry** skill"*
- `skills/ml-security/references/REFERENCE.md:208` → *"see model-drift-detection skill"*
- `skills/model-monitoring/references/REFERENCE.md:89, 209, 219` → cites `model-drift-detection` and `model-registry`
- `skills/model-serving/references/REFERENCE.md:270, 320` → cites `model-registry`
- `skills/model-training/references/REFERENCE.md:253` → cites `model-registry`

Additionally, cross-skill references to `ARTIFACT_CONTRACT.md` use three inconsistent formats:
- `skills/model-monitoring/SKILL.md:432` and `skills/model-serving/SKILL.md:314`: `skills/ml-cicd/references/ARTIFACT_CONTRACT.md`
- `skills/model-training/SKILL.md:25`: `ml-cicd/references/ARTIFACT_CONTRACT.md` (missing `skills/` prefix)
- `skills/ml-testing/SKILL.md:171`: `` `ml-cicd`'s `ARTIFACT_CONTRACT.md` ``

### 5. Kept skills — outdated tool & model references
- **`skills/llm-deployment/SKILL.md`:**
  - Gives **TGI** (`Text Generation Inference`) a full dedicated section (§2, lines 69–88) and prominent table/frontmatter billing, even though Hugging Face moved TGI into maintenance mode in late 2025; meanwhile **SGLang** is absent from the engine matrix.
  - Uses `meta-llama/Llama-3.1-8B-Instruct` across §1, §2, §5, and §6 (lines 40, 53, 62, 75, 145, 208), inconsistent with `Qwen3-8B` used in §3 and `llm-fine-tuning`.
- **`skills/model-serving/SKILL.md` (and `skills/ml-cicd/SKILL.md`):**
  - Cites **TorchServe** (`model-serving/SKILL.md:310`, `ml-cicd/SKILL.md:80`), which PyTorch officially archived/deprecated in 2025.
  - `model-serving/SKILL.md:212` uses `FROM python:3.11-slim` while `ml-cicd` uses `python:3.12-slim`.
- **`skills/ml-security/SKILL.md`:**
  - Frontmatter and §3/§2/References cite **TensorFlow Privacy** (`DPKerasSGDOptimizer`, lines 6, 99 — unmaintained / incompatible with Keras 3), **Foolbox** (lines 5, 71 — dormant), and **CleverHans** (line 227 — effectively archived). Prefer Opacus + IBM ART / TorchAttacks.
- **`skills/llm-evaluation/SKILL.md` (and `skills/observability/SKILL.md`, `skills/cost-optimization/SKILL.md`):**
  - Defaults `llm_judge` / `llm_pairwise_judge` (lines 88, 106) to `model="gpt-5"`, which `cost-optimization/SKILL.md:189` marks as `legacy, EOL 2026-12-11` (likewise `observability/SKILL.md:89` and `cost-optimization/SKILL.md:223`).
  - `compute_perplexity` (`llm-evaluation/SKILL.md:63`) defaults to 2019 `gpt2`.
- **`skills/llm-guardrails/SKILL.md`:**
  - §2 (`OutputGuardrails`, line 117) defaults to 2020 `unitary/toxic-bert`.
  - §3 NeMo Guardrails config (lines 184–191) lists flows (`check jailbreak`, `check pii`, `check toxicity`, `check factuality`) without showing or referencing the required Colang / library rail setup.
- **`skills/llm-agents/SKILL.md`:**
  - References description (line 331) lists `AutoGen` and `Semantic Kernel` as separate frameworks (Microsoft consolidated them into Microsoft Agent Framework).
- **`skills/model-training/SKILL.md`:**
  - §5 (line 165) uses 2018 `bert-base-uncased` as the HuggingFace `Trainer` example (consider `answerdotai/ModernBERT-base` or `microsoft/deberta-v3-base`).

### 6. Kept skills — filler content and sections that can be trimmed
- **`skills/model-serving/SKILL.md`:**
  - §4 TensorRT (lines 160–161) is a dead 2-line stub (`# NVIDIA TensorRT...` + `import tensorrt as trt` with no implementation) — either show `trtexec` / ONNX-TensorRT conversion or remove the stub.
  - §3 `batch_predict` (lines 125–146) claims *"so only one chunk sits in memory at a time"*, yet accumulates every chunk into `results = []` and calls `pd.concat(results)` at the end; stream each batch to a `pq.ParquetWriter` instead.
- **`skills/llm-prompt-engineering/SKILL.md`:**
  - §1 (`Zero-Shot & Few-Shot`, `CoT`, `ReAct`, lines 33–90) spends ~60 lines on textbook prompt literals (`"The product arrived on time..."`, apples word problem, text-parsed ReAct) that agents already know; the pattern table above §1 already covers this.
  - §4 `sanitize_user_input` (lines 195–204) does brittle substring replacement of common words (`"disregard"`, `"system:"`, `"assistant:"`) — corrupting legitimate user text — and overlaps with `llm-guardrails` §1. Keep the delimiter/role-separation pattern in `build_safe_prompt` and drop the naive blocklist filter.
- **`skills/llm-agents/SKILL.md`:**
  - §2 `StateGraph` (lines 140–182) chains 3 nearly identical LLM-call stub nodes linearly with `add_edge` while writing an unread `next_action` field, contradicting the preceding sentence (*"Use `StateGraph` directly when you need explicit typed state, branching, cycles..."*). Replace with a short conditional-branch or retry-cycle example.
  - §3 CrewAI (lines 186–237) is ~52 lines of repetitive toy role/goal/backstory boilerplate that could be cut in half.
- **`skills/llm-evaluation/SKILL.md`:**
  - §4 (`evaluate_safety`, lines 155–176) and §5 (`LLMEvaluator`, lines 180–213) are generic loop wrappers whose actual logic (`is_refusal`, `verify_factual`, `m.compute`) is left unimplemented; trim or point directly to `scripts/evaluate_llm.py` and `scripts/safety_eval.py`.
- **`skills/llm-guardrails/SKILL.md`:**
  - §1 (`InputGuardrails`, lines 50–103) + §4 (`GuardrailPipeline`, lines 206–238) devote ~85 lines to a naive regex/substring demo even though §1 warns blocklists are trivially bypassed. Condense to a short pattern and point to `scripts/guardrails_pipeline.py` and the real framework integrations in §3.
- **`skills/llm-rag/SKILL.md`:**
  - Line 39 imports `UnstructuredHTMLLoader` and never uses it.
  - §7 `transform_query` (line 206) calls `json.loads(llm.invoke(multi_prompt).content)` without structured output, which breaks on markdown-fenced JSON and contradicts `llm-prompt-engineering` §2.

---

## OK

Things checked that are solid and require no changes.

- **`skills/llm-fine-tuning/` merge:** Best-integrated merge in the repo. The decision tree, comparison table, and §1–§5 smoothly unify LoRA/QLoRA/DPO, sequence-level knowledge distillation (license gate, Bedrock Converse, keep/strip `<think>`, curation, relative student-vs-teacher eval), adapter merging, and live-verified SageMaker/Liger kernel operational lessons.
- **`skills/model-monitoring/` merge:** Cleanly deduplicated Evidently 0.7+ (merging both sources' `Report`/`Dataset`/`DataDefinition`/`include_tests=True` blocks into §1), sequenced drift → performance/ground truth → Prometheus alerting coherently, and cleaned unbacked buzzwords (NannyML, Alibi Detect, sequential detectors) out of the frontmatter.
- **`skills/data-pipelines/` merge:** Clean integration of batch/incremental/Kafka ingestion, Delta/Iceberg, DVC/LakeFS, Great Expectations 1.x, Pandera 0.20+, YAML contracts, and unified PyArrow schema evolution (`pa.unify_schemas` + breaking-change checks combined in §6).
- **`skills/ml-cicd/` merge:** Strong conceptual cohesion around the registry as promotion boundary; `MLflow 3.x` aliases and `SageMaker` approval status are cleanly unified in §4, and `skills/ml-cicd/references/ARTIFACT_CONTRACT.md` was accurately updated to reference the new skill names (`ml-pipelines`, `ml-cicd`, `model-monitoring`).
- **`skills/cost-optimization/` §1 table:** Unified ML Compute / ML Serving / ML Architecture / LLM API levers table is genuinely integrated rather than concatenated.
- **`model-serving` vs `llm-deployment` descriptions:** Gold-standard symmetric mutual boundary clauses (`for classical ML serving use model-serving` ↔ `for LLM serving stacks (vLLM, TGI, Ollama), use llm-deployment`). Use this exact pattern to fix the asymmetric pairs above.
- **All 8 `llm-*` frontmatter descriptions:** Concise (45–68 words), specific, and consistently include outbound boundary clauses.
- **Heavy trims on `ml-security` (499 → 235 lines), `ml-testing` (292 → 186 lines), and `model-training` (362 → 231 lines):** Well executed. Removed stub pointer sections while preserving live-verified technical details (random-start PGD, deny-wins RBAC, `slowapi` wiring, `pandera.pandas`, warmed-up `perf_counter` p95 latency, `torch.amp`, DDP `sampler.set_epoch`, SageMaker SDK v3 `ModelTrainer`).
- **High-signal sections preserved in kept skills:** `llm-data` (on-policy DPO warning, Argilla 2.x API, trigram MinHash LSH fallback, 13-gram decontamination), `llm-deployment` §7 (live-verified SageMaker LMI gotchas), and `llm-evaluation` §6 (Negative Controls for scorer validation).
- **File accounting & SKILL.md cross-links:** Every script and reference file from all 28 source skills is accounted for in `skills/` with zero missing or unreferenced scripts, and zero stale cross-skill names remain in any `skills/*/SKILL.md`.
- **Dropping `ml-solution-design`:** Correct decision — consulting intake questionnaires belong outside a technical coding-skill set.

---

## Resolution

All Critical (1–6) and Warning (1–6) items have been addressed on `main`.

### Critical Fixes Applied
1. **`observability` vs `model-monitoring` routing:** Qualified `model-monitoring` as traditional/classical ML monitoring, drift detection, and retraining triggers, and added symmetric mutual boundary clauses to both frontmatters (`model-monitoring` ↔ `observability`, plus `observability` → `cost-optimization`).
2. **`cost-optimization` routing boundaries:** Added explicit frontmatter boundaries clarifying ownership of pricing, budgeting, ROI, GPU/model tier selection, spot resilience, and routing/caching/Batch API economics, routing live telemetry → `observability`, prompt authoring → `llm-prompt-engineering`, training loops → `model-training`, and serving stacks → `model-serving`.
3. **`ml-testing` vs `data-pipelines` vs `ml-cicd` routing:** Removed `"data contracts"` from `ml-testing`'s frontmatter (routed to `data-pipelines`), distinguished pytest/behavioral suites (`ml-testing`) from git-triggered CI/CD and registry promotion (`ml-cicd`), and added reciprocal boundary clauses across all three.
4. **`observability` §4 `FeedbackCollector.log_interaction()`:** Restored `log_interaction()` from `_source/llm-observability/SKILL.md` and split §4 into separate `4.1 Classic ML: Slice Analysis & Fairness Metrics` and `4.2 LLM: User Feedback Loop` subsections.
5. **`ml-pipelines` dropped content:** Restored the `PipelineFailureRate` and `PipelineRunTooSlow` Prometheus alerting rules in §6 from `_source/ml-pipeline-orchestration/SKILL.md`, and restored basic manual MLflow run logging (`log_params`, stepped `log_metric`, `log_artifact`, tags) with a defined `study` object before the nested Optuna loop in §5.1.
6. **`llm-rag` LangChain 1.x compatibility:** Replaced `langchain_experimental.text_splitter.SemanticChunker` with `MarkdownHeaderTextSplitter`, replaced `SentenceTransformer` passed to Chroma with `langchain_huggingface.HuggingFaceEmbeddings`, and replaced removed `langchain.retrievers.EnsembleRetriever` with a `RunnableLambda` Reciprocal Rank Fusion (`hybrid_rrf`) helper.

### Warning Fixes Applied
1. **Symmetric frontmatter boundaries:** Added reciprocal boundary clauses for `ml-security` ↔ `llm-guardrails` (and `observability`), `ml-testing` ↔ `llm-evaluation`, `model-training` ↔ `llm-fine-tuning`, and `ml-pipelines` ↔ `ml-cicd`.
2. **Merge seams:**
   - `ml-pipelines`: Wired `TriggerDagRunOperator` into the §3 DAG, removed the unused `PythonOperator` import from §3, added compact `Asset`/`ShortCircuitOperator` examples in §4, and added §5.2 showing MLflow `run_id`/`model_uri` passed across Airflow tasks via XCom.
   - `observability`: Split §4 into independent classic-ML and LLM subsections and explicitly scoped §5 as LLM-only alerting rules pointing classical ML alerts to `model-monitoring`.
   - `features`: Updated the Architecture diagram to show both feature engineering and the Feast feature store, removed unused `import numpy as np`, defined `user_source` (`FileSource`), restored the `value_type=ValueType.*` deprecation note, connected `get_historical_features()`/`get_online_features()` to the §3 `ColumnTransformer` pipeline, and explained/defaulted `PushSource`.
3. **Content loss / bugs in merged skills:**
   - `cost-optimization`: Restored `should_checkpoint()` in `SpotInstanceCheckpointer`, fixed `submit_batch()` to use `with open(path, "rb") as fh:`, updated `ModelRouter.MODELS["complex"]` from EOL `gpt-5` to `claude-sonnet-5`, and gated `GradScaler("cuda", enabled=not use_bf16)` so BF16 does not use loss scaling.
   - `ml-cicd`: Restored `mlflow.register_model` + `update_model_version` for existing runs, `tf_model.save("saved_model/")`, `log_model_lineage()`, and `rollback_model()`; removed unused `datetime`/`timezone` imports; updated `ci/check_gates.py` to accept `--config` and `--metrics` flags.
   - `llm-fine-tuning`: Trimmed duplicated §2 formatting/validation code to a pointer to `llm-data` (§4 & §6) and `scripts/prepare_dataset.py`; restored the Qwen3 `enable_thinking=False` rendering gotcha and EventBridge → Step Functions launch-and-release note.
   - `data-pipelines`: Added `retry=retry_if_not_exception_type(ValidationError)` to `ingest_with_retry()` to stop retrying deterministic validation failures and duplicating DLQ entries; added a schema note distinguishing inline `contract:` YAML from flat `scripts/data_contract.py` YAML.
4. **Stale skill names & `ARTIFACT_CONTRACT.md` paths:** Replaced all removed skill name references across `skills/ml-pipelines/references/REFERENCE.md`, `skills/ml-security/references/REFERENCE.md`, `skills/model-monitoring/references/REFERENCE.md` (including `data-validation` → `data-pipelines` at line 265), `skills/model-serving/references/REFERENCE.md`, `skills/model-training/references/REFERENCE.md`, and `skills/model-serving/scripts/serve_model.py:10`. Standardized cross-skill `ARTIFACT_CONTRACT.md` citations to `skills/ml-cicd/references/ARTIFACT_CONTRACT.md`.
5. **Outdated tool/model references:**
   - `llm-deployment`: Added **SGLang** as §2 and to the engine matrix, demoted TGI to legacy/maintenance mode, standardized examples on `Qwen/Qwen3-8B`, and fixed `--gpu-memory-utilization` flag typo.
   - `model-serving` & `ml-cicd`: Updated TorchServe references to note archival/prefer Triton or BentoML, aligned Dockerfile to `python:3.12-slim`, and updated `llm-deployment` cross-references from TGI to SGLang.
   - `ml-security`: Removed TensorFlow Privacy, Foolbox, and CleverHans from active guidance/frontmatter in favor of Opacus, IBM ART, and TorchAttacks.
   - `llm-evaluation`, `observability`, `cost-optimization`: Removed EOL `gpt-5` from `observability` pricing and `cost-optimization` `ModelRouter`, updated `llm-evaluation` judges to `gpt-5-mini` (with frontier cross-family note referencing `claude-sonnet-5`/`claude-opus-5`), and updated `compute_perplexity` default from `gpt2` to `Qwen/Qwen3-0.6B`.
   - `llm-guardrails`: Replaced `unitary/toxic-bert` with `unitary/unbiased-toxic-roberta` (plus `omni-moderation-latest` note) and added a sibling `config/rails.co` Colang flow example for NeMo Guardrails.
   - `llm-agents`: Noted that AutoGen and Semantic Kernel were consolidated into Microsoft Agent Framework.
   - `model-training`: Replaced `bert-base-uncased` with `answerdotai/ModernBERT-base`.
6. **Filler trimmed / corrected:**
   - `model-serving`: Streamed `batch_predict` via `pq.ParquetWriter` instead of accumulating chunks in memory; replaced the dead `import tensorrt as trt` stub with the `trtexec` CLI command.
   - `llm-prompt-engineering`: Trimmed ~60 lines of textbook prompt literals from §1 and removed the naive `sanitize_user_input` blocklist filter in §4 while keeping delimiter/role separation.
   - `llm-agents`: Replaced the linear `StateGraph` stub chain with a conditional-branch retry loop (and updated §5 HITL to match the refactored `AgentState`); trimmed CrewAI boilerplate by half.
   - `llm-evaluation`: Replaced unimplemented loop wrappers in §4/§5 with direct CLI invocations of `scripts/safety_eval.py` and `scripts/evaluate_llm.py`.
   - `llm-guardrails`: Condensed the naive regex/substring demo in §1 and §4 to a minimal `redact_pii` helper plus pointers to `scripts/guardrails_pipeline.py` and §3 framework integrations.
   - `llm-rag`: Removed unused `UnstructuredHTMLLoader` import and updated `transform_query` to use `with_structured_output(ExpandedQueries)` instead of `json.loads`.

### Verification
- All 19 `skills/*/SKILL.md` files pass YAML frontmatter parsing, balanced code-fence checks, and `ast.parse()` across all Python code blocks (0 syntax errors).
- `python3 -m py_compile skills/model-serving/scripts/serve_model.py` succeeds.
- Zero stale removed skill names remain in `skills/` (only the markdown anchor `#4-data-validation-testing-patterns` and filenames/URLs/comments).

### Intentionally Not Changed
- **Model IDs for replacing `gpt-5`:** Used `claude-sonnet-5` / `claude-opus-5` / `gpt-5-mini` from the repo's verified 2026-07 pricing table rather than introducing unverified model IDs (`gpt-6-luna` / `claude-sonnet-5-6`) without confirmed pricing.
- **`cost-optimization` dropped prose-to-code snippets** (`SemanticCache`, `compress_prompt`, `CostAwareLLMPipeline`, `distillation_loss`): Left concise because working implementations already live in `scripts/cache_manager.py`, `scripts/cost_optimizer.py`, and `scripts/model_compress.py`.
- **`skills/llm-data/SKILL.md` / `llm-evaluation/scripts/` / `observability/scripts/`**: Kept existing working script defaults (`gpt-5-mini`) consistent with the repo pricing table.
