import argparse
import requests

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3:4b")
    args = parser.parse_args()
    tags = requests.get("http://localhost:11434/api/tags", timeout=10)
    tags.raise_for_status()
    names = [m["name"] for m in tags.json().get("models", [])]
    print("Ollama is reachable.")
    print("Installed models:", names or "(none)")
    if not any(n == args.model or n.startswith(args.model + ":") for n in names):
        raise SystemExit(f"Model {args.model!r} is not installed. Run: ollama pull {args.model}")
    test = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": args.model, "prompt": 'Return exactly: {"status":"ok"}',
              "stream": False, "format": "json",
              "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 40}},
        timeout=300,
    )
    test.raise_for_status()
    print("Generation smoke test:", test.json().get("response", ""))

if __name__ == "__main__":
    main()
