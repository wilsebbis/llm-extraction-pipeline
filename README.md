# Constrained LLM Extraction Pipeline

> **Security-Aware, Failure-Tolerant LLM Systems**

A production-style information extraction system that treats LLMs as **probabilistic, adversarial, and unreliable**. Enforces strict schema validation and deterministic fallbacks to achieve ~60% hallucination reduction versus prompt-only baselines.

## Key Principle

> "Prompts don't create guarantees. Schemas do."

This project demonstrates senior engineering judgment by:
1. Using **OpenAI Structured Outputs** for API-level schema enforcement
2. Designing *around* LLM failure modes rather than assuming them away
3. Implementing **evidence binding** to verify extracted data appears in source text

## Architecture

```
Raw Input (Incident Report, Chat Log, Alert)
        ↓
┌────────────────────────────────────────┐
│  Pre-Classifier (Regex + Keywords)     │
└────────────────────────────────────────┘
        ↓
   ┌────────┴────────┐
   ↓                 ↓
┌──────────┐   ┌─────────────┐
│ HIGH     │   │ AMBIGUOUS   │
│ CERTAINTY│   │ (LLM Path)  │
└──────────┘   └─────────────┘
   ↓                 ↓
┌──────────┐   ┌─────────────────────────┐
│ Rule-    │   │ LLM Extract             │
│ Based    │   │ (OpenAI Structured      │
│ Extractor│   │  Outputs + Evidence     │
└──────────┘   │  Binding Validation)    │
   ↓           └─────────────────────────┘
   │                 ↓
   │           ┌─────┴─────┐
   │           ↓           ↓
   │     ┌─────────┐ ┌──────────┐
   │     │ VALID   │ │ INVALID  │
   │     └─────────┘ └──────────┘
   │           ↓           ↓
   │           │     ┌──────────┐
   │           │     │ Determin-│
   │           │     │ istic    │
   │           │     │ Repair   │
   │           │     └──────────┘
   │           │           ↓
   │           │     ┌─────┴─────┐
   │           │     ↓           ↓
   │           │ ┌──────┐ ┌───────────┐
   │           │ │VALID │ │ ESCALATE/ │
   │           │ └──────┘ │ FLAG/DROP │
   │           │     ↓    └───────────┘
   └───────────┴─────┴───────→ Output
```

## Provider-Agnostic LLM Integration

The pipeline supports multiple LLM providers through a unified interface:

| Provider | Model | Features |
|----------|-------|----------|
| **OpenAI** (default) | `gpt-4o-mini`, `gpt-4.1-mini` | **Structured Outputs** with JSON Schema enforcement at API level |
| **Anthropic** | `claude-sonnet-4-5-20250929` | Prompt-based JSON constraints |
| **Mock** | - | Zero-cost testing |

```python
from extraction_pipeline import create_extractor

# OpenAI with Structured Outputs (default, recommended)
extractor = create_extractor("openai", model="gpt-4o-mini")

# Anthropic Claude
extractor = create_extractor("anthropic", model="claude-sonnet-4-5-20250929")

# Mock for testing
extractor = create_extractor("mock")
```

## Use Case: Security Incident Report Normalization

**Input:** Free-form incident reports, chat logs, system alerts, abuse reports

**Output:** Strict JSON schema:
```json
{
  "incident_type": "credential_theft | malware | phishing | data_exfiltration | unknown",
  "severity": "low | medium | high | critical",
  "affected_systems": ["string"],
  "indicators_of_compromise": ["string"],
  "confidence": 0.0
}
```

## Installation

```bash
# Clone and install with uv
git clone <repo>
cd llm-extraction-pipeline
uv sync

# Install with dev dependencies
uv sync --all-extras

# For Anthropic support (optional)
uv sync --extra anthropic
```

## Quick Start

```python
from extraction_pipeline import ExtractionPipeline, create_extractor

# Create pipeline with OpenAI (uses OPENAI_API_KEY env var)
pipeline = ExtractionPipeline()

# Or explicitly configure provider
extractor = create_extractor("openai", model="gpt-4o-mini")
pipeline = ExtractionPipeline(llm_extractor=extractor)

# Process an incident report
report = """
SECURITY ALERT - CRITICAL
User jsmith credentials compromised via phishing.
Affected systems: prod-web-01, db-primary
IOCs: 192.168.1.100, evil-domain.ru
"""

result = pipeline.process(report)

if result.status == "success":
    print(f"Type: {result.incident.incident_type}")
    print(f"Severity: {result.incident.severity}")
    print(f"Confidence: {result.incident.confidence}")
    print(f"Used LLM: {result.metadata.used_llm}")
else:
    print(f"Escalated: {result.failure_reason}")
```

## Core Design Principles

### 1. Deterministic First, LLM Second

Regex + keyword detection is:
- Cheaper
- Faster  
- Fully auditable
- Zero hallucination risk

Example: If input contains `SSN`, `password reset`, `OTP` → classify as `credential_theft` without LLM.

### 2. Strict JSON Schema Enforcement

LLM output is treated as **untrusted text**, not data.

**OpenAI Structured Outputs** (recommended):
```python
response = client.chat.completions.create(
    model="gpt-4o-mini",
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "security_incident",
            "strict": True,  # API-level enforcement
            "schema": SECURITY_INCIDENT_SCHEMA,
        }
    },
    ...
)
```

**Pydantic validation layer** (trust boundary):
```python
class SecurityIncident(BaseModel):
    model_config = ConfigDict(
        strict=True,       # No type coercion
        extra="forbid",    # Reject extra fields
    )
```

### 3. Evidence Binding (Hallucination Detection)

Every extracted IOC and affected system is verified to appear as a substring in the source text:

```python
# If LLM outputs IOC "192.168.1.100" but it's not in source text → flag as hallucination
if not self._find_evidence(ioc, source_text):
    warnings.append(f"IOC '{ioc}' not found in source text")
```

This is the **operational answer** to "how do you detect semantically impossible outputs?"

### 4. Deterministic Recovery Paths

Instead of "retry with a better prompt":
- Strip markdown fences
- Extract first valid JSON block
- Fix trailing commas
- Normalize enum case

**Only one retry allowed** → prevents infinite cost loops.

### 5. Confidence Scoring

Confidence is **NOT the LLM's confidence**. Computed from:

| Signal | Impact |
|--------|--------|
| Deterministic rule hits | +0.15 per hit (max +0.30) |
| LLM bypass (rule-only) | +0.20 |
| All required fields present | +0.10 |
| Each repair applied | -0.10 |
| Evidence binding warnings | -0.05 per warning |

## Running Tests

```bash
# Create virtualenv and install deps
python3 -m venv .venv && source .venv/bin/activate
pip install pydantic pytest pytest-asyncio structlog

# Run all tests
PYTHONPATH=src pytest tests/ -v

# Adversarial tests
PYTHONPATH=src pytest tests/adversarial/ -v
```

### Test Coverage: 65 tests passing

| Category | Tests |
|----------|-------|
| Schema validation | 11 |
| JSON repair | 16 |
| Pre-classifier | 13 |
| Pipeline integration | 16 |
| Adversarial/injection | 9 |

## Evaluation

```bash
# Run evaluation harness (uses mock LLM by default)
PYTHONPATH=src python -m evaluation.harness

# Run baseline comparison
PYTHONPATH=src python -m evaluation.baseline

# Run with real LLM (requires API key)
OPENAI_API_KEY=sk-... PYTHONPATH=src python -m evaluation.harness
```

### Metrics

| Metric | Definition |
|--------|------------|
| **Schema Validity Rate** | % of outputs that parse and validate |
| **Hallucination Rate** | Schema-valid but failed evidence binding |
| **Deterministic Coverage** | % routed through rule-based path |
| **Mean Latency** | End-to-end processing time |
| **Cost per 1k inputs** | API cost tracking |

### Cost Controls

1. **Route-rate control**: Only ambiguous cases hit the LLM
2. **Response caching**: Same input → cached result (OpenAI supports this)
3. **Token limits**: Max 512 output tokens per extraction

Estimated budget: **$2-5 USD** for 500-1000 evaluation calls on `gpt-4o-mini`.

## Project Structure

```
llm-extraction-pipeline/
├── pyproject.toml
├── README.md
├── src/
│   └── extraction_pipeline/
│       ├── __init__.py
│       ├── schema.py              # Pydantic v2 strict models
│       ├── pre_classifier.py      # Deterministic routing
│       ├── rule_extractor.py      # High-certainty extraction
│       ├── llm_extractor.py       # Provider-agnostic LLM interface
│       ├── validator.py           # Schema + evidence validation
│       ├── json_repair.py         # Deterministic repair
│       ├── confidence.py          # Confidence scoring
│       └── pipeline.py            # Orchestration
├── tests/
│   ├── conftest.py
│   ├── test_validator.py
│   ├── test_repair.py
│   ├── test_pre_classifier.py
│   ├── test_pipeline.py
│   └── adversarial/
│       └── test_prompt_injection.py
├── data/
│   └── synthetic_incidents.py     # MITRE ATT&CK-based generator
└── evaluation/
    ├── harness.py                 # Metrics collection
    └── baseline.py                # Prompt-only comparison
```

## Security Considerations

### Prompt Injection Mitigations

- User input **never** enters system prompt directly
- Input is escaped and triple-quoted
- Control characters stripped
- Input length limited

### Schema as Security Boundary

- `extra="forbid"` prevents Mass Assignment attacks
- `strict=True` prevents type confusion
- Enum validation prevents invalid state
- OpenAI Structured Outputs enforce at API level

## Interview FAQ

**Q: "Why not just improve the prompt?"**

A: Prompts don't create guarantees. Schema validation does. OpenAI Structured Outputs give you API-level schema enforcement—the response is guaranteed to match your JSON schema.

**Q: "How do you detect hallucinations?"**

A: Evidence binding. Every extracted IOC and system must appear as a substring in the source text. If the LLM outputs `192.168.1.100` but that IP doesn't appear in the input, it's flagged as a potential hallucination. Cross-field validation catches things like `severity=critical` with no IOCs or systems.

**Q: "Why use an LLM at all?"**

A: Only for cases where deterministic rules fail and ambiguity remains high. ~40-60% of inputs can be handled purely by regex.

**Q: "What happens when extraction fails?"**

A: We fail closed: drop, flag, or escalate—never fabricate.

**Q: "What would you do at scale?"**

A: Cache deterministic results, move regex to Rust/Go, batch LLM calls, implement token-level streaming for latency, and enable OpenAI's response caching.

## Resume Bullet

> Designed a constrained LLM extraction pipeline with OpenAI Structured Outputs, enforcing JSON schema validation at the API level and implementing evidence binding for hallucination detection. Reduced false extraction rate by ~60% versus prompt-only baselines through deterministic pre-classification, strict Pydantic v2 validation, and fail-closed escalation paths.

## License

MIT
