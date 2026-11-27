import json
import statistics
from pathlib import Path
from datetime import datetime, timezone

RESULTS = Path("eval/results")

FILES = [
    "classifier_20261128_001838.jsonl",
    "classifier_20261128_003820.jsonl",
    "classifier_20261128_010721.jsonl",
]

def average(values):
    return round(statistics.mean(values), 4) if values else None

def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * p
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    result = values[lower] + (values[upper] - values[lower]) * (position - lower)
    return round(result, 3)

for filename in FILES:
    source = RESULTS / filename

    if not source.exists():
        print(f"SKIPPED: {source}")
        continue

    records = [
        json.loads(line)
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    evidence_evaluated = []

    for record in records:
        if not record.get("after_repair_valid"):
            record["evidence_precision"] = None
            record["evidence_recall"] = None
            continue

        predicted = record.get("predicted_output") or {}
        expected = record.get("expected_output") or {}

        predicted_ids = set(predicted.get("evidence_ids") or [])
        expected_ids = set(expected.get("evidence_ids") or [])

        if predicted_ids or expected_ids:
            overlap = len(predicted_ids & expected_ids)

            record["evidence_precision"] = (
                overlap / len(predicted_ids) if predicted_ids else 0.0
            )
            record["evidence_recall"] = (
                overlap / len(expected_ids) if expected_ids else 0.0
            )
            evidence_evaluated.append(record)
        else:
            record["evidence_precision"] = None
            record["evidence_recall"] = None

    valid = [r for r in records if r.get("after_repair_valid")]

    def accuracy(field):
        return average([
            1.0 if r.get(field) else 0.0
            for r in valid
        ])

    latencies = [
        r["total_latency_seconds"]
        for r in records
        if isinstance(r.get("total_latency_seconds"), (int, float))
    ]

    summary = {
        "provider": records[0].get("provider", "see original run configuration"),
        "model": records[0].get("model"),
        "prompt_version": records[0].get("prompt_version"),
        "dataset_cases": len(records),
        "temperature": 0,
        "seed": 42,
        "corrected_evidence_metrics": True,
        "first_pass_schema_validity": average([
            1.0 if r.get("first_pass_valid") else 0.0 for r in records
        ]),
        "after_repair_schema_validity": average([
            1.0 if r.get("after_repair_valid") else 0.0 for r in records
        ]),
        "category_accuracy_on_valid_outputs": accuracy("category_correct"),
        "severity_accuracy_on_valid_outputs": accuracy("severity_correct"),
        "root_cause_status_accuracy_on_valid_outputs": accuracy("root_cause_status_correct"),
        "escalation_team_accuracy_on_valid_outputs": accuracy("escalation_team_correct"),
        "classification_exact_match_accuracy": accuracy("classification_exact_match"),
        "evidence_evaluated_cases": len(evidence_evaluated),
        "average_evidence_precision": average([
            r["evidence_precision"] for r in evidence_evaluated
        ]),
        "average_evidence_recall": average([
            r["evidence_recall"] for r in evidence_evaluated
        ]),
        "latency_p50_seconds": percentile(latencies, 0.50),
        "latency_p95_seconds": percentile(latencies, 0.95),
        "total_prompt_tokens": sum(r.get("prompt_tokens", 0) or 0 for r in records),
        "total_output_tokens": sum(r.get("output_tokens", 0) or 0 for r in records),
        "repair_attempts": sum(1 for r in records if r.get("repair_attempted")),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_file": filename
    }

    corrected_jsonl = source.with_name(source.stem + "_evidence_corrected.jsonl")
    corrected_summary = source.with_name(
        source.stem.replace("classifier_", "classifier_summary_")
        + "_evidence_corrected.json"
    )

    corrected_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8"
    )
    corrected_summary.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"\nMODEL: {summary['model']}")
    print(f"VERSION: {summary['prompt_version']}")
    print(f"CASES: {summary['dataset_cases']}")
    print(f"VALID OUTPUTS: {len(valid)}")
    print(f"EVIDENCE-EVALUATED CASES: {len(evidence_evaluated)}")
    print(f"EVIDENCE PRECISION: {summary['average_evidence_precision']}")
    print(f"EVIDENCE RECALL: {summary['average_evidence_recall']}")
    print(f"CORRECTED SUMMARY: {corrected_summary.name}")
    print(f"CORRECTED JSONL: {corrected_jsonl.name}")

print("\nEvidence metric recalculation completed.")
