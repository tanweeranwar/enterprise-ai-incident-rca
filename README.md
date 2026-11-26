# Enterprise AI Incident Intelligence & RCA

BITS Pilani PCAM ZG516 – Applied Generative AI, Assignment 2 (Part B)

## Goal
A reproducible, versioned prompt-registry pipeline for synthetic enterprise production incidents:
1. Incident extraction
2. Root-cause classification
3. Resolution validation
4. RCA report generation

All examples are synthetic. Do not add employer, customer, credential, or production-confidential data.

## Environment
- Windows 11, Python 3.11+
- Ollama installed
- 16 GB system RAM, CPU-only

## Model plan for this machine
Start with one small local model for development:
```powershell
ollama pull qwen3:4b
ollama run qwen3:4b
```
Exit the interactive chat with `/bye`. Verify the API:
```powershell
ollama list
ollama ps
```
The project calls Ollama at `http://localhost:11434`.

The assignment requires cross-family evaluation: Qwen, DeepSeek and `gpt-oss-20b`.
Do not assume all three should be loaded simultaneously. On a 16 GB CPU-only laptop,
run one at a time, use a short context, and close other memory-heavy applications.
`gpt-oss:20b` is approximately 14 GB in the default Ollama build and leaves very little
headroom on a 16 GB machine. Treat it as a constrained local trial only; if it cannot
run reliably, use an approved hosted open-weight endpoint and report provider/hardware.
A smaller DeepSeek tag may be used for pipeline development, but the final report must
identify the exact model tag and must not misrepresent a smaller model as the required
cross-family model.

Suggested staged pulls (check available tags with `ollama show <tag>` first):
```powershell
ollama pull deepseek-r1:1.5b
ollama pull gpt-oss:20b
```
Use `qwen3:4b` for initial development. Do not pull all models until disk space is checked.

## Setup
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Run
```powershell
python -m pytest
python scripts/check_ollama.py --model qwen3:4b
python eval/evaluate.py --model qwen3:4b --prompt-version 1.0.0
```

## Current scaffold status
- [x] Initial repository structure
- [x] Four prompt registry entries (starter drafts)
- [x] Registry loader and Jinja2 renderer
- [x] Pydantic v2 starter contracts
- [x] Ollama client and health-check script
- [ ] Expand every prompt to >=500 meaningful tokenizer-counted tokens
- [ ] Reach >=4,000 total prompt tokens (no filler)
- [ ] Curate >=20 original, checked golden cases (including >=4 edge/adversarial)
- [ ] Complete evaluation metrics and per-case logs
- [ ] Run all three permitted model families
- [ ] Evaluate one prompt's v1/v2 difference
- [ ] Write report (maximum 8 pages)

The starter YAML prompts are deliberately not claimed to satisfy the 4,000-token requirement yet.
Token counts must be measured with a tokenizer appropriate to a target model and recorded.

## Academic integrity
AI assistance was used for initial project scaffolding and boilerplate. The student must
author/verify business rules, prompt content, golden labels, analysis, and conclusions.
