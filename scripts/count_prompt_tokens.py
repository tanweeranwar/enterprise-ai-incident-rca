
from pathlib import Path
import sys
import yaml
import tiktoken

PROMPT_DIR = Path(__file__).resolve().parents[1] / "registry" / "prompts"
MINIMUM_TOTAL_TOKENS = 4000

encoding = tiktoken.get_encoding("cl100k_base")


def main():
    files = sorted(PROMPT_DIR.glob("*.yaml"))

    if not files:
        print("No YAML prompt files found.")
        sys.exit(1)

    total_tokens = 0

    print("\nPROMPT TEMPLATE TOKEN REPORT")
    print("=" * 60)

    for file in files:
        data = yaml.safe_load(file.read_text(encoding="utf-8"))

        if not isinstance(data, dict) or not isinstance(data.get("template"), str):
            print(f"ERROR: Missing template in {file.name}")
            sys.exit(1)

        template = data["template"]
        count = len(encoding.encode(template))
        total_tokens += count

        print(f"{file.name:<35} {count:>8,}")

    print("=" * 60)
    print(f"{'TOTAL TEMPLATE TOKENS':<35} {total_tokens:>8,}")
    print(f"Minimum required: {MINIMUM_TOTAL_TOKENS:,}")
    print(
        "Status:",
        "PASS (estimated count)" if total_tokens >= MINIMUM_TOTAL_TOKENS
        else "BELOW TARGET"
    )
    print(
        "\nTokenizer: cl100k_base. This is an estimate, "
        "not the native tokenizer count for Qwen3 or Llama."
    )

    if total_tokens < MINIMUM_TOTAL_TOKENS:
        sys.exit(1)


if __name__ == "__main__":
    main()
