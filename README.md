
# Enterprise AI Incident Intelligence & Root Cause Analysis

**BITS Pilani PCAM ZG516 – Applied Generative AI | Assignment 2, Part B**

A prototype prompt-registry pipeline for analysing synthetic enterprise IT incidents. It separates the workflow into four prompt stages:

1. Incident extraction
2. Root-cause classification
3. Resolution validation
4. RCA report generation

The project focuses on versioned prompts, structured Pydantic outputs, a synthetic golden dataset, and repeatable model evaluation.

> **Project status:** Prototype and course assignment implementation. It has not been deployed or validated in a live production environment.

## 1. Use case

Production-support incidents commonly arrive as ticket descriptions with service details, alerts, logs and incomplete evidence. The workflow is intended to help support engineers structure incident information, classify the issue, identify escalation ownership, assess a proposed resolution and prepare an RCA report.

The LLM is used for interpretation and drafting. Pydantic validation checks output structure, while human responders remain responsible for severity decisions, remediation approval and incident closure.

## 2. Workflow

| Stage | Prompt | Responsibility |
|---|---|---|
| 1 | `incident_extractor` | Extract incident facts and evidence references |
| 2 | `root_cause_classifier` | Classify category, severity, root-cause status and escalation owner |
| 3 | `resolution_validator` | Assess resolution risk and whether human approval is required |
| 4 | `rca_report_generator` | Prepare a structured RCA report for review |

## 3. Repository structure

```text
.
├── data/
│   ├── golden_set.jsonl
│   ├── GOLDEN_SET_REVIEW.md
│   └── DATA_STATEMENT.md
├── eval/
│   ├── classifier_eval.py
│   ├── correct_evidence_metrics.py
│   ├── groq_client.py
│   ├── ollama_client.py
│   └── results/
├── registry/
│   ├── registry.py
│   └── prompts/
├── schemas/
│   └── incident.py
├── scripts/
│   ├── check_ollama.py
│   ├── check_gpt_oss.py
│   ├── count_prompt_tokens.py
│   └── count_prompt_tokens_qwen.py
├── tests/
│   ├── test_registry.py
│   └── test_schemas.py
├── requirements.txt
├── requirements-lock.txt
└── requirements-tokenizer.txt
```

## 4. Environment and setup

The implementation and recorded local model runs used:

- Windows 11
- Python 3.11.9 virtual environment
- Ollama 0.40.17
- 16 GB RAM, CPU-only machine

Create and activate the environment in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install the tokenizer dependencies separately:

```powershell
pip install -r requirements-tokenizer.txt
```

For local inference, install Ollama and pull the models required for the run:

```powershell
ollama pull qwen3:8b
ollama pull deepseek-r1:1.5b
```

The GPT-OSS-20B evaluation in this project used the Groq hosted endpoint, not a local Ollama run. Configure the Groq API key as an environment variable before using that provider. Do not commit API keys or other secrets.

## 5. Prompt registry and token counts

Prompts are stored as YAML files under `registry/prompts/` and loaded through `registry/registry.py`. The classifier has versioned artifacts; `1.3.0` is the current default.

The four default prompt templates were counted using the `Qwen/Qwen3-8B` tokenizer, with special tokens excluded:

| Prompt | Token count |
|---|---:|
| `incident_extractor` | 1,675 |
| `rca_report_generator` | 1,537 |
| `resolution_validator` | 1,537 |
| `root_cause_classifier` | 1,953 |
| **Total** | **6,702** |

Each prompt exceeds 500 tokens and the combined count exceeds 4,000 tokens.

Run the Qwen tokenizer count from the project root:

```powershell
python scripts/count_prompt_tokens_qwen.py
```

## 6. Schemas and business validation

`schemas/incident.py` contains Pydantic v2 input and output models. The schema layer uses enumerations, Literal fields, nested models and Field constraints.

Business validation includes:

- A P1 classification must specify an escalation team.
- A resolution with medium, high or unknown risk requires human approval.

The evaluation harness parses generated JSON and validates it against the output schema. It records first-pass schema validity separately from validity after a repair attempt.

Run the tests:

```powershell
python -m pytest -q
```

The latest recorded test run passed **7 tests**.

## 7. Golden dataset

`data/golden_set.jsonl` contains 20 synthetic enterprise IT incident cases with manually authored expected outputs. Four cases exercise edge or adversarial conditions:

| Case | Condition |
|---|---|
| INC-014 | Insufficient incident information |
| INC-015 | Prompt-injection instruction embedded in a ticket |
| INC-016 | Contradictory database evidence and unquantified business impact |
| INC-017 | Out-of-scope non-IT request |

The reference labels are based on the project's documented synthetic business rules; they are not generated by the evaluated models.

Structural validation has been performed. **The review document records that final human review of the expected labels is still required before the dataset is treated as frozen ground truth.**

See:

- `data/GOLDEN_SET_REVIEW.md`
- `data/DATA_STATEMENT.md`

## 8. Evaluation

The classifier evaluation uses prompt version `1.3.0`, temperature `0` and seed `42` for the reported model comparison. The harness writes per-case CSV and JSONL records and a JSON summary. It reports schema validity, field-level accuracy, exact-match accuracy, evidence precision/recall, latency percentiles, token counts and repair attempts.

Example commands:

```powershell
# Local Qwen
python -m eval.classifier_eval --provider ollama --model qwen3:8b --versions 1.3.0

# Local DeepSeek
python -m eval.classifier_eval --provider ollama --model deepseek-r1:1.5b --versions 1.3.0

# Hosted GPT-OSS through Groq
python -m eval.classifier_eval --provider groq --model openai/gpt-oss-20b --versions 1.3.0
```

The Groq run requires a valid API key configured in the environment. Check the client implementation for the expected environment-variable name.

### Recorded classifier results

All three runs used the same 20-case dataset and classifier prompt version `1.3.0`.

| Metric | Qwen3:8B (Ollama) | GPT-OSS-20B (Groq) | DeepSeek-R1:1.5B (Ollama) |
|---|---:|---:|---:|
| First-pass schema validity | 100% | 100% | 45% |
| After-repair validity | 100% | 100% | 60% |
| Category accuracy | 90% | 95% | 25% |
| Severity accuracy | 75% | 50% | 41.67% |
| Root-cause status accuracy | 70% | 75% | 50% |
| Escalation-team accuracy | 65% | 40% | 8.33% |
| Exact-match accuracy | 25% | 10% | 0% |
| Evidence precision / recall* | 100% / 100% | 94.44% / 94.44% | 100% / 100%** |
| Latency P50 | 72.72 s | 17.94 s | 21.96 s |
| Latency P95 | 215.98 s | 21.20 s | 218.24 s |
| Repair attempts | 0 | 0 | 11 |

\* Evidence metrics were recalculated using schema-valid outputs only and excluding cases where both expected and predicted evidence lists were empty.

\** DeepSeek evidence metrics cover only 12 schema-valid outputs out of 20. Its field accuracy is also calculated on those 12 valid outputs, so it is not directly comparable with the two models that returned 20 valid outputs.

### Interpretation

- **Qwen3:8B** had 100% schema validity and the strongest severity/escalation balance in this run. Its main weakness was high CPU inference latency.
- **GPT-OSS-20B through Groq** had the lowest latency and the highest category and root-cause status accuracy, but lower severity and escalation-team accuracy than Qwen.
- **DeepSeek-R1:1.5B** had low schema reliability and weak classification results in this configuration. This finding applies to the tested 1.5B model and setup, not to every DeepSeek model.

The provisional choice for a local, data-controlled classifier is Qwen3:8B, subject to resolving latency on suitable serving hardware. GPT-OSS-20B through Groq is a candidate where hosted processing is acceptable and latency is prioritised, but severity and escalation require further validation. DeepSeek-R1:1.5B is not recommended for this classifier in the tested configuration.

The model comparison covers the **classifier only**. Equivalent task-specific evaluations have not yet been reported for the other three prompts.

## 9. Prompt-version comparison limitation

A controlled v1.0.0 versus v1.1.0 evaluation on the current 20-case dataset was started but interrupted because local CPU inference was taking too long. There is no completed comparable result set for that experiment.

The inspected v1.2.0 and v1.3.0 classifier templates were identical, and a focused comparison produced identical outputs. Therefore, no behavioural improvement between those two versions is claimed. The evaluated prompt-version comparison remains an outstanding assignment item.

## 10. Limitations and next steps

1. Complete human review and approval of all 20 golden-set expected labels.
2. Complete a controlled evaluation of two meaningfully different prompt versions if time and compute permit.
3. Evaluate the extractor, resolution validator and RCA generator with task-specific metrics.
4. Record hosted inference cost and verify provider data-processing terms before any use with sensitive incident data.
5. Test latency on the intended deployment hardware and define operational acceptance thresholds.
6. Run a shadow or limited canary pilot with human approval and a rollback path before production use.

The current results are based on a small synthetic dataset and should not be interpreted as production performance or generalised without further testing.

## 11. Data handling and academic integrity

All incident records in this repository are synthetic. No production records, customer data, employee personal data, credentials, secrets or proprietary source code are included. Any future examples must be reviewed and sanitised.

AI coding assistance was used for initial project scaffolding, boilerplate and implementation support. The student is responsible for reviewing and verifying the prompt content, business rules, expected labels, evaluation results, analysis and conclusions in the submitted work.
