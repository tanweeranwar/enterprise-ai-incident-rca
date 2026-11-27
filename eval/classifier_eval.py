from __future__ import annotations

import argparse
import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from eval.ollama_client import OllamaClient
from eval.groq_client import GroqClient
from registry.registry import PromptRegistry
from schemas.incident import ClassificationOutput


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "golden_set.jsonl"
RESULTS = ROOT / "eval" / "results"


def load_cases() -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in DATASET.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def parse_json(text: str) -> dict[str, Any]:
    text = text.strip()

    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError("No JSON object found in model response")
        value = json.loads(match.group(0))

    if not isinstance(value, dict):
        raise ValueError("Model response must be a JSON object")

    return value


def validate_output(raw: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        data = parse_json(raw)
        validated = ClassificationOutput.model_validate(data)
        return validated.model_dump(mode="json"), None
    except (ValueError, ValidationError, json.JSONDecodeError) as exc:
        return None, str(exc)


def repair_prompt(original_prompt: str, invalid_response: str, error: str) -> str:
    return f"""
You are a JSON output repair assistant.

Return a corrected JSON object that satisfies the required output structure.
Do not invent incident facts. Preserve the original model's conclusions where
they comply with the schema. Correct missing, invalid or inconsistent fields.

ORIGINAL TASK:
{original_prompt}

INVALID RESPONSE:
{invalid_response}

VALIDATION ERROR:
{error}

Return only the corrected JSON object.
"""


def run_case(
    client: Any,
    registry: PromptRegistry,
    model: str,
    version: str,
    record: dict[str, Any],
) -> dict[str, Any]:

    prompt_entry = registry.get("root_cause_classifier", version)

    model_config = prompt_entry.get("model_variants", {}).get(model, {})
    defaults = prompt_entry.get("default_params", {})

    variables = {
        "extracted_incident": json.dumps(
            record["input"]["extracted_incident"],
            ensure_ascii=False,
            indent=2,
        )
    }

    rendered = registry.render(
        "root_cause_classifier",
        variables,
        version=version,
    )

    params = {
        "think": model_config.get("think", False),
        "format": model_config.get("format", "json"),
        "options": {
            "temperature": defaults.get("temperature", 0),
            "seed": 42,
            "num_predict": defaults.get("num_predict", 1200),
            "num_ctx": defaults.get("num_ctx", 8192),
        },
    }

    first = client.generate_json(model, rendered, params)
    first_valid, first_error = validate_output(first["response"])

    final_output = first_valid
    repair = None
    repaired_valid = None

    if first_valid is None:
        repair = client.generate_json(
            model,
            repair_prompt(rendered, first["response"], first_error or ""),
            params,
        )
        repaired_valid, _ = validate_output(repair["response"])
        final_output = repaired_valid

    expected = record["expected_output"]

    result = {
        "case_id": record["case_id"],
        "prompt_id": "root_cause_classifier",
        "prompt_version": version,
        "model": model,
        "category_tag": record["category_tag"],
        "difficulty": record["difficulty"],
        "first_pass_valid": first_valid is not None,
        "repair_attempted": repair is not None,
        "after_repair_valid": final_output is not None,
        "first_pass_error": first_error,
        "predicted_output": final_output,
        "expected_output": expected,
        "category_correct": (
            final_output is not None
            and final_output["category"] == expected["category"]
        ),
        "severity_correct": (
            final_output is not None
            and final_output["severity"] == expected["severity"]
        ),
        "root_cause_status_correct": (
            final_output is not None
            and final_output["root_cause_status"]
            == expected["root_cause_status"]
        ),
        "escalation_team_correct": (
            final_output is not None
            and final_output["escalation_team"]
            == expected["escalation_team"]
        ),
        "classification_exact_match": (
            final_output is not None
            and final_output["category"] == expected["category"]
            and final_output["severity"] == expected["severity"]
            and final_output["root_cause_status"]
                == expected["root_cause_status"]
            and final_output["escalation_team"]
                == expected["escalation_team"]
        ),
        "first_pass_latency_seconds": first["duration_seconds"],
        "repair_latency_seconds": (
            repair["duration_seconds"] if repair else 0
        ),
        "total_latency_seconds": (
            first["duration_seconds"]
            + (repair["duration_seconds"] if repair else 0)
        ),
        "prompt_tokens": first["prompt_tokens"] + (
            repair["prompt_tokens"] if repair else 0
        ),
        "output_tokens": first["output_tokens"] + (
            repair["output_tokens"] if repair else 0
        ),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    if final_output is not None:
        predicted_evidence = set(final_output.get("evidence_ids", []))
        expected_evidence = set(expected.get("evidence_ids", []))

        # Exclude cases where neither side identifies evidence.
        if predicted_evidence or expected_evidence:
            overlap = len(predicted_evidence & expected_evidence)

            result["evidence_precision"] = (
                overlap / len(predicted_evidence)
                if predicted_evidence else 0.0
            )

            result["evidence_recall"] = (
                overlap / len(expected_evidence)
                if expected_evidence else 0.0
            )
        else:
            result["evidence_precision"] = None
            result["evidence_recall"] = None
    else:
        result["evidence_precision"] = None
        result["evidence_recall"] = None

    return result


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(results)

    if not results:
        return {
            "cases": 0,
            "first_pass_schema_validity": 0.0,
            "after_repair_schema_validity": 0.0,
            "category_accuracy_on_valid_outputs": 0.0,
            "severity_accuracy_on_valid_outputs": 0.0,
            "root_cause_status_accuracy_on_valid_outputs": 0.0,
            "escalation_team_accuracy_on_valid_outputs": 0.0,
            "classification_exact_match_accuracy": 0.0,
            "evidence_evaluated_cases": 0,
            "average_evidence_precision": None,
            "average_evidence_recall": None,
            "latency_p50_seconds": 0.0,
            "latency_p95_seconds": 0.0,
            "total_prompt_tokens": 0,
            "total_output_tokens": 0,
            "repair_attempts": 0,
        }

    valid = [
        r for r in results
        if r["after_repair_valid"]
    ]

    latencies = [
        r["total_latency_seconds"]
        for r in results
    ]

    def accuracy(field: str) -> float:
        return round(
            sum(bool(r[field]) for r in valid) / len(valid), 4
        ) if valid else 0.0

    # Exclude cases where neither prediction nor ground truth
    # contains evidence IDs.
    evidence_results = [
        r for r in valid
        if r.get("evidence_precision") is not None
        and r.get("evidence_recall") is not None
    ]

    ordered = sorted(latencies)

    return {
        "cases": count,

        "first_pass_schema_validity": round(
            sum(r["first_pass_valid"] for r in results) / count,
            4
        ),

        "after_repair_schema_validity": round(
            len(valid) / count,
            4
        ),

        "category_accuracy_on_valid_outputs": accuracy(
            "category_correct"
        ),

        "severity_accuracy_on_valid_outputs": accuracy(
            "severity_correct"
        ),

        "root_cause_status_accuracy_on_valid_outputs": accuracy(
            "root_cause_status_correct"
        ),

        "escalation_team_accuracy_on_valid_outputs": accuracy(
            "escalation_team_correct"
        ),

        "classification_exact_match_accuracy": accuracy(
            "classification_exact_match"
        ),

        "evidence_evaluated_cases": len(evidence_results),

        "average_evidence_precision": round(
            statistics.mean(
                r["evidence_precision"]
                for r in evidence_results
            ),
            4
        ) if evidence_results else None,

        "average_evidence_recall": round(
            statistics.mean(
                r["evidence_recall"]
                for r in evidence_results
            ),
            4
        ) if evidence_results else None,

        "latency_p50_seconds": round(
            statistics.median(latencies),
            3
        ),

        "latency_p95_seconds": round(
            ordered[
                min(
                    len(ordered) - 1,
                    int(0.95 * len(ordered))
                )
            ],
            3
        ),

        "total_prompt_tokens": sum(
            r["prompt_tokens"] for r in results
        ),

        "total_output_tokens": sum(
            r["output_tokens"] for r in results
        ),

        "repair_attempts": sum(
            r["repair_attempted"] for r in results
        ),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["ollama", "groq"], default="ollama")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument(
        "--versions",
        nargs="+",
        default=["1.0.0", "1.1.0"],
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--case-ids", nargs="+", default=None)
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)

    cases = load_cases()

    if args.case_ids:
        available_ids = {case["case_id"] for case in cases}
        unknown_ids = set(args.case_ids) - available_ids
        if unknown_ids:
            raise SystemExit(f"Unknown case IDs: {sorted(unknown_ids)}")
        cases = [
            case for case in cases
            if case["case_id"] in args.case_ids
        ]

    if args.limit > 0:
        cases = cases[:args.limit]

    if not cases:
        raise SystemExit("No evaluation cases selected.")

    if args.provider == "groq":
        client = GroqClient()
    else:
        client = OllamaClient()
    registry = PromptRegistry(ROOT / "registry" / "prompts")

    all_results = []
    summaries = {}

    for version in args.versions:
        print(f"\nEvaluating {args.model} | classifier v{version}")
        version_results = []

        for index, record in enumerate(cases, start=1):
            print(
                f"  [{index}/{len(cases)}] {record['case_id']}",
                end=" ... ",
                flush=True,
            )

            try:
                result = run_case(
                    client, registry, args.model, version, record
                )
                version_results.append(result)
                all_results.append(result)

                status = (
                    "VALID"
                    if result["after_repair_valid"]
                    else "INVALID"
                )
                print(
                    f"{status} | "
                    f"{result['total_latency_seconds']:.1f}s"
                )

            except Exception as exc:
                print(f"ERROR: {type(exc).__name__}: {exc}")
                failed_result = {
                    "case_id": record["case_id"],
                    "prompt_id": "root_cause_classifier",
                    "prompt_version": version,
                    "model": args.model,
                    "error": f"{type(exc).__name__}: {exc}",
                    "after_repair_valid": False,
                    "first_pass_valid": False,
                    "repair_attempted": False,
                    "total_latency_seconds": 0,
                    "prompt_tokens": 0,
                    "output_tokens": 0,
                }
                version_results.append(failed_result)
                all_results.append(failed_result)

        if version_results:
            summaries[version] = summarize(version_results)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    jsonl_path = RESULTS / f"classifier_{timestamp}.jsonl"
    csv_path = RESULTS / f"classifier_{timestamp}.csv"
    summary_path = RESULTS / f"classifier_summary_{timestamp}.json"

    with jsonl_path.open("w", encoding="utf-8") as file:
        for result in all_results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")

    import pandas as pd
    pd.DataFrame(all_results).to_csv(csv_path, index=False)

    summary = {
        "provider": args.provider,
        "model": args.model,
        "dataset_cases": len(cases),
        "temperature": 0,
        "seed": 42,
        "prompt_versions": summaries,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Accuracy is calculated only on schema-valid final outputs."
    }

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n========== EVALUATION SUMMARY ==========")
    print(json.dumps(summary, indent=2))
    print("\nFiles created:")
    print(jsonl_path)
    print(csv_path)
    print(summary_path)


if __name__ == "__main__":
    main()
