import argparse
from pathlib import Path
import json
import requests
from registry.registry import PromptRegistry

def call_ollama(model: str, prompt: str, timeout: int = 300) -> dict:
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": model, "prompt": prompt, "stream": False,
              "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 800}},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt-version", default="1.0.0")
    args = parser.parse_args()
    registry = PromptRegistry()
    # Smoke-test the first prompt. Full golden-set orchestration is the next milestone.
    rendered = registry.render(
        "incident_extractor",
        {"incident_text": "Synthetic test: payment-api returned HTTP 503 after database connection timeout."},
        version=args.prompt_version,
    )
    result = call_ollama(args.model, rendered)
    print(json.dumps({
        "model": args.model,
        "prompt_id": "incident_extractor",
        "prompt_version": args.prompt_version,
        "response": result.get("response", ""),
        "total_duration_ns": result.get("total_duration"),
        "prompt_eval_count": result.get("prompt_eval_count"),
        "eval_count": result.get("eval_count"),
        "status": "smoke_test_only_not_assignment_evaluation"
    }, indent=2))

if __name__ == "__main__":
    main()
