from pathlib import Path
import sys
import yaml
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
PROMPT_DIR = ROOT / "registry" / "prompts"

MODEL_TOKENIZER = "Qwen/Qwen3-8B"
MINIMUM_PER_PROMPT = 500
MINIMUM_TOTAL = 4000
EXPECTED_PROMPTS = 4


def main():
    print(f"Loading tokenizer: {MODEL_TOKENIZER}")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_TOKENIZER,
        trust_remote_code=True
    )

    selected = {}

    for path in sorted(PROMPT_DIR.glob("*.yaml")):
        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)

        if not isinstance(data, dict):
            continue

        if data.get("default_version") is True:
            prompt_id = data.get("id")
            template = data.get("template")

            if not prompt_id or not isinstance(template, str):
                print(f"ERROR: Invalid prompt metadata: {path.name}")
                sys.exit(1)

            if prompt_id in selected:
                print(f"ERROR: Multiple defaults found for {prompt_id}")
                sys.exit(1)

            selected[prompt_id] = (path.name, template)

    print("\nQWEN3 NATIVE PROMPT TOKEN REPORT")
    print("=" * 75)

    if len(selected) != EXPECTED_PROMPTS:
        print(f"ERROR: Expected {EXPECTED_PROMPTS} active prompts.")
        print(f"Found {len(selected)}: {list(selected.keys())}")
        sys.exit(1)

    total_tokens = 0
    passed = True

    for prompt_id, (filename, template) in sorted(selected.items()):
        count = len(tokenizer.encode(template, add_special_tokens=False))
        total_tokens += count

        status = "PASS" if count >= MINIMUM_PER_PROMPT else "FAIL"
        if count < MINIMUM_PER_PROMPT:
            passed = False

        print(f"{prompt_id:<30} {count:>8,} tokens  {status}")
        print(f"  File: {filename}")

    print("=" * 75)
    print(f"TOTAL PROMPTS: {len(selected)}")
    print(f"TOTAL TOKENS:  {total_tokens:,}")
    print(f"MINIMUM TOTAL: {MINIMUM_TOTAL:,}")

    if total_tokens < MINIMUM_TOTAL:
        passed = False

    print("\nOVERALL:", "PASS" if passed else "FAIL")

    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
