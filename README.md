# ML Skills

Refined, consolidated ML/AI skills for AI coding agents. Built by merging and improving a set of 28 original skills down to a focused collection of ~16.

## Philosophy

- **Less is more.** Every skill's description costs context tokens on every request. Fewer, sharper skills beat many overlapping ones.
- **Clear boundaries.** Each skill has a distinct domain with minimal overlap. Trigger descriptions are precise so the agent knows exactly when to load each one.
- **Production-tested.** Content is drawn from real-world ML engineering practice, not theory.

## Consolidation Plan

### Merged skills

| Before | After | Reason |
|---|---|---|
| `model-monitoring` + `model-drift-detection` | `model-monitoring` | Drift detection is a subset of monitoring |
| `ml-cost-optimization` + `llm-cost-optimization` | `cost-optimization` | One for GPU/infra, one for API — same concern |
| `model-observability` + `llm-observability` | `observability` | Two flavors of the same discipline |
| `ml-cicd` + `model-registry` | `ml-cicd` | Registry is part of the deployment pipeline |
| `llm-fine-tuning` + `llm-distillation` | `llm-fine-tuning` | Distillation is a fine-tuning technique |
| `ml-pipeline-orchestration` + `ml-experiment-tracking` | `ml-pipelines` | Both manage ML workflows |
| `data-ingestion` + `data-validation` | `data-pipelines` | Both about data pipelines |
| `feature-engineering` + `feature-store` | `features` | Both about features |

### Dropped skills

| Skill | Reason |
|---|---|
| `ml-solution-design` | Consulting/engagement framework, not a technical skill |

### Kept separate (distinct concerns)

| Skills | Why separate |
|---|---|
| `ml-security` / `llm-guardrails` | Infra security vs output safety — different concerns |
| `ml-testing` / `llm-evaluation` | Trad ML testing vs LLM eval — different concerns |
| `model-serving` / `llm-deployment` | Traditional ML serving vs LLM-specific serving (vLLM, TGI) |

## Final Skill Set (16 skills)

### LLM (8)
- `llm-agents` — Agent architectures, tool use, multi-agent systems
- `llm-data` — Training data preparation, fine-tuning datasets
- `llm-deployment` — vLLM, TGI, quantization, LLM serving
- `llm-evaluation` — Metrics, benchmarks, LLM-as-judge
- `llm-fine-tuning` — LoRA, QLoRA, RLHF, distillation
- `llm-guardrails` — Safety, content filtering, jailbreak prevention
- `llm-prompt-engineering` — Prompt design, versioning, optimization
- `llm-rag` — RAG pipelines, chunking, vector stores

### ML Platform (5)
- `cost-optimization` — GPU + LLM API cost optimization
- `ml-cicd` — CI/CD, model registry, deployment pipelines
- `ml-pipelines` — Orchestration (Airflow, Kubeflow) + experiment tracking
- `ml-security` — Adversarial attacks, privacy, compliance
- `ml-testing` — Testing pyramid, quality gates
- `model-training` — Training pipelines, hyperparameter tuning

### ML Production (3)
- `model-monitoring` — Performance monitoring, drift detection, alerting
- `model-serving` — Model deployment, scaling, A/B testing
- `observability` — Logging, tracing, explainability (ML + LLM)

### Data (2)
- `data-pipelines` — Ingestion + validation
- `features` — Feature engineering + feature stores

## Directory Structure

```
ml-skills/
├── README.md           # This file
├── skills/             # Refined skills (the output)
│   ├── llm-agents/
│   │   └── SKILL.md
│   ├── llm-data/
│   │   └── SKILL.md
│   └── ...
└── _source/            # Original 28 skills (reference only, not distributed)
    ├── llm-rag/
    ├── model-monitoring/
    └── ...
```

## License

MIT
