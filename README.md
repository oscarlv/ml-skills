# ML Skills

Refined ML/AI skills for AI coding agents. 19 focused skills covering the full ML lifecycle — from data pipelines to LLM deployment to production monitoring.

## Philosophy

- **Less is more.** Every skill's description costs context tokens on every request. Fewer, sharper skills beat many overlapping ones.
- **Clear boundaries.** Each skill has a distinct domain with minimal overlap. Trigger descriptions include explicit boundary clauses so the agent knows exactly when to load each one — and when to route elsewhere.
- **Production-tested.** Content is drawn from real-world ML engineering practice, not theory.

## Skills (19)

### LLM (8)
- `llm-agents` — Agent architectures, tool use, multi-agent systems
- `llm-data` — Training data preparation, fine-tuning datasets
- `llm-deployment` — vLLM, SGLang, quantization, LLM serving
- `llm-evaluation` — Metrics, benchmarks, LLM-as-judge
- `llm-fine-tuning` — LoRA, QLoRA, RLHF, distillation
- `llm-guardrails` — Safety, content filtering, jailbreak prevention
- `llm-prompt-engineering` — Prompt design, versioning, optimization
- `llm-rag` — RAG pipelines, chunking, vector stores

### ML Platform (6)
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
└── skills/             # The 19 skills
    ├── llm-agents/
    │   ├── SKILL.md
    │   ├── references/
    │   └── scripts/
    ├── llm-data/
    └── ...
```

Each skill follows the same structure:
- `SKILL.md` — YAML frontmatter (name, description with boundary clauses) + skill content
- `references/` — Deep-dive reference material
- `scripts/` — Working code examples

## License

MIT
