---
name: ml-security
description: >
  Secure traditional ML systems, artifacts, APIs, and training data against threats and compliance risks.
  Covers OWASP ML Top 10, MITRE ATLAS threat modeling, adversarial attacks and training (FGSM, PGD, IBM ART,
  TorchAttacks), data poisoning and model extraction defenses, differential privacy (Opacus), federated
  learning security, artifact signing and supply chain scanning, RBAC, TLS/mTLS serving with input validation
  and rate limiting, PII detection/anonymization (k-anonymity), and GDPR/CCPA/HIPAA compliance.
  Use when threat-modeling or hardening ML pipelines and endpoints, testing adversarial robustness, scanning
  model artifacts, or implementing privacy-preserving ML; for LLM prompt-injection, jailbreak, and runtime
  output safety use `llm-guardrails`, and for runtime fairness slice analysis use `observability`.
---

# ML Security

Defend machine learning systems across data, training, artifacts, and serving endpoints against ML-specific threats (adversarial inputs, poisoning, extraction, inversion, supply chain compromise) while meeting privacy and compliance obligations. For LLM prompt-injection, jailbreak, and output-safety defenses, use **`llm-guardrails`**.

## When to Use

- Threat-modeling an ML system against OWASP ML Top 10 and MITRE ATLAS
- Evaluating adversarial robustness (FGSM, PGD, black-box attacks) and applying adversarial training
- Implementing differential privacy (Opacus), PII masking, or k-anonymity verification
- Hardening serving endpoints (TLS 1.3/mTLS, auth, Pydantic input validation, `slowapi` rate limiting)
- Setting up model registry RBAC, artifact signing, provenance tracking, or supply chain scanning
- Auditing fairness metrics or preparing GDPR/CCPA/HIPAA/DPIA compliance controls

## 1. Threat Landscape

Map threat models to **both** frameworks:

- **OWASP ML Top 10**: ML01 Input Manipulation · ML02 Data Poisoning · ML03 Model Inversion · ML04 Membership Inference · ML05 Model Theft · ML06 AI Supply Chain · ML07 Transfer Learning Attack · ML08 Model Skewing · ML09 Output Integrity · ML10 Model Poisoning.
- **MITRE ATLAS**: Reconnaissance (`AML.T0006/T0007`), Resource Development (`T0002/T0005`), Initial Access (`T0010/T0019`), Persistence (`T0018/T0020`), Attack Staging (`T0043`), Exfiltration (`T0024.000–002`: membership inference, inversion, extraction), Impact (`T0029/T0031/T0034`). Verify current technique IDs at `https://atlas.mitre.org/techniques` before citing in audits.

## 2. Adversarial Attacks & Defenses

**PGD** requires a uniform random start inside the ε-ball (Madry et al., 2018); omitting it degrades the attack to weaker BIM/I-FGSM and inflates reported robustness.

```python
import torch

def fgsm_attack(model, images, labels, epsilon, loss_fn):
    images = images.clone().detach().requires_grad_(True)
    loss = loss_fn(model(images), labels)
    model.zero_grad()
    loss.backward()
    return torch.clamp(images + epsilon * images.grad.sign(), 0, 1).detach()

def pgd_attack(model, images, labels, epsilon, alpha, steps, loss_fn, random_start=True):
    adv = images.clone().detach()
    if random_start:
        adv = torch.clamp(adv + torch.empty_like(adv).uniform_(-epsilon, epsilon), 0, 1).detach()
    for _ in range(steps):
        adv.requires_grad_(True)
        loss = loss_fn(model(adv), labels)
        model.zero_grad()
        loss.backward()
        eta = torch.clamp(adv + alpha * adv.grad.sign() - images, -epsilon, epsilon)
        adv = torch.clamp(images + eta, 0, 1).detach()
    return adv

def adversarial_training_step(model, images, labels, epsilon, alpha, steps, loss_fn, optimizer):
    model.eval()
    adv = pgd_attack(model, images, labels, epsilon, alpha, steps, loss_fn)
    model.train()
    loss = loss_fn(model(adv), labels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
```

For black-box evaluation, use **IBM ART** (`art.attacks.evasion`) or **TorchAttacks** (`torchattacks.PGD`) — ART also covers poisoning, extraction, and inference attacks. Additional defenses—input preprocessing, randomized smoothing, ensemble adversarial training, and certified bounds (IBP/CROWN)—are covered in [references/REFERENCE.md](references/REFERENCE.md).

## 3. Differential Privacy

Track **epsilon (ε)** (privacy budget; lower = stronger, typically 1–10) and **delta (δ)** (usually `< 1/n`).

```python
# PyTorch with Opacus
from opacus import PrivacyEngine

def train_with_dp(model, train_loader, epochs=10, target_epsilon=8.0,
                  target_delta=1e-5, max_grad_norm=1.0, lr=1e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    engine = PrivacyEngine()
    model, optimizer, train_loader = engine.make_private_with_epsilon(
        module=model, optimizer=optimizer, data_loader=train_loader,
        epochs=epochs, target_epsilon=target_epsilon,
        target_delta=target_delta, max_grad_norm=max_grad_norm,
    )
    loss_fn = torch.nn.CrossEntropyLoss()
    for epoch in range(epochs):
        for x, y in train_loader:
            optimizer.zero_grad()
            loss_fn(model(x), y).backward()
            optimizer.step()
    return model, engine.get_epsilon(delta=target_delta)
```

- Prefer **Opacus** (PyTorch) for actively maintained differentially private training; TensorFlow Privacy is unmaintained and incompatible with Keras 3.

## 4. Access Control (RBAC)

Explicit denies must take precedence over **every** grant, including `ADMIN`—otherwise break-glass admin accounts cannot be scoped down and compromised admin tokens bypass deny lists.

```python
from dataclasses import dataclass, field
from enum import Enum
from typing import Set

class Permission(Enum):
    MODEL_READ = "model:read"; MODEL_WRITE = "model:write"
    MODEL_DEPLOY = "model:deploy"; MODEL_DELETE = "model:delete"
    MODEL_PREDICT = "model:predict"; DATA_READ = "data:read"
    AUDIT_READ = "audit:read"; ADMIN = "admin"

P = Permission
ROLES = {
    "viewer": {P.MODEL_READ},
    "data_scientist": {P.MODEL_READ, P.MODEL_WRITE, P.DATA_READ, P.MODEL_PREDICT},
    "ml_engineer": {P.MODEL_READ, P.MODEL_WRITE, P.MODEL_DEPLOY, P.DATA_READ, P.MODEL_PREDICT},
    "auditor": {P.MODEL_READ, P.DATA_READ, P.AUDIT_READ},
    "admin": {P.ADMIN},
}

@dataclass
class AccessPolicy:
    user_id: str
    roles: Set[str] = field(default_factory=set)
    extra: Set[Permission] = field(default_factory=set)
    denied: Set[Permission] = field(default_factory=set)

    def has_permission(self, perm: Permission) -> bool:
        if perm in self.denied:
            return False
        granted = set(self.extra)
        for role in self.roles:
            granted.update(ROLES.get(role, set()))
        return Permission.ADMIN in granted or perm in granted
```

## 5. Secure Model Serving (TLS, Input Validation, Rate Limiting)

Enforce **TLS 1.3** (mTLS for internal services), authenticate every request, validate tensor shape/dtype/bounds/NaN/Inf/payload size before inference, and wire `slowapi` completely (`app.state.limiter` + `RateLimitExceeded` handler + `request: Request` parameter—otherwise decorated routes crash instead of returning `429`).

```python
from typing import List
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

app = FastAPI()
security = HTTPBearer()
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

class MLInput(BaseModel):
    features: List[float] = Field(..., min_length=10, max_length=10)

    @field_validator("features")
    @classmethod
    def check_bounds(cls, v: List[float]) -> List[float]:
        if any(not (-1000 <= x <= 1000) for x in v):
            raise ValueError("Feature out of range [-1000, 1000]")
        return v

@app.post("/predict")
@limiter.limit("100/minute")
async def predict(
    request: Request,
    payload: MLInput,
    creds: HTTPAuthorizationCredentials = Depends(security),
):
    if not verify_token(creds.credentials):
        raise HTTPException(status_code=401, detail="Invalid token")
    return model.predict(payload.features)
```

## 6. PII Detection & Anonymization

Use `scripts/privacy_guard.py` (11 regex categories, Luhn mod-10 validation for credit cards, typed masking, DataFrame helpers, and `k`-anonymity verification):

```python
from privacy_guard import PIIDetector, PIIMasker, DataAnonymizer

masked_text, matches = PIIMasker().mask_text(raw_text)
findings = PIIDetector().detect_in_columns(df)
masked_df = PIIMasker().mask_dataframe(df, columns=["notes"])
is_k_anon = DataAnonymizer.verify_k_anonymity(df, quasi_identifiers=["age_bin", "zip3"], k=5)
```

- **Regex is not compliance**: pattern matching misses names, addresses, and free-text identifiers, so it cannot establish HIPAA Safe Harbor de-identification on its own. Pair with an NER engine (Microsoft Presidio, AWS Comprehend Medical, GCP DLP).
- **Generalization is not k-anonymity**: always call `verify_k_anonymity` / `enforce_k_anonymity` after bucketing quasi-identifiers.

## 7. Security Review Checklist

| Area | Essential Controls |
|------|--------------------|
| **Threat Model** | Mapped to OWASP ML Top 10 & MITRE ATLAS; incident response plan defined |
| **Robustness** | FGSM/PGD baseline measured; poisoning & extraction monitoring configured |
| **Privacy** | PII scanned + NER-verified; DP budget tracked where required; k-anonymity verified |
| **Supply Chain** | `pip-audit`, `trivy`, `fickling` (pickle risks), `gitleaks`, signed artifacts (Sigstore/cosign) |
| **Access & Serving** | Registry RBAC (deny-wins); TLS 1.3 / mTLS; auth + input bounds + NaN/Inf check + rate limits |
| **Governance** | Vault/secrets manager; structured audit logs for data/model/prediction access; fairness metrics |

## Best Practices

1. **Eliminate untrusted pickle**—prefer `safetensors`, ONNX, or signed artifacts verified before load.
2. **Validate inputs strictly** (shape, dtype, NaN/Inf, bounds, byte size) before touching model code.
3. **Rate-limit and audit prediction endpoints** to detect model extraction and scraping.
4. **Always use random-start PGD** for robustness testing; single-step FGSM overestimates safety.
5. **Pair regex PII scans with NER** and verify k-anonymity rather than assuming generalization suffices.
6. **Enforce deny-wins RBAC** on registries, datasets, and deployment triggers; store secrets in a vault.
7. **Scan dependencies and container images in CI** (`pip-audit`, `trivy`, `fickling`, `gitleaks`).
8. **Document provenance and fairness metrics** before promoting regulated models.

## Scripts

- `scripts/security_scan.py` — ML security scanner (robustness smoke checks, input validation, artifact integrity, dependency scanning, PII detection).
- `scripts/privacy_guard.py` — Differential privacy wrapper, Luhn-validated PII detection/masking, DataFrame anonymization, and k-anonymity enforcement.

## References

- [references/REFERENCE.md](references/REFERENCE.md) — OWASP ML Top 10 & MITRE ATLAS catalogs, IBM ART / TorchAttacks comparison, DP epsilon/delta tuning, data poisoning/extraction/inversion/federated learning defenses, artifact signing (HMAC/Sigstore), supply chain scanning, secret management, audit logging, fairness auditing, and GDPR/CCPA/HIPAA compliance guides.

## Related Skills

- **`llm-guardrails`** — Prompt injection, jailbreak defense, toxicity/hallucination filtering, and LLM output safety.
- **`data-pipelines`** — Data poisoning checks and PII scrubbing during ingestion.
- **`ml-cicd`** — Artifact signing, provenance tracking, OIDC, and registry RBAC.
- **`model-serving`** — Endpoint hardening, TLS/mTLS, and rate limiting in production.
- **`observability`** — Prediction audit trails and fairness slice analysis.
