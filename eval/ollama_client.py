from __future__ import annotations

import time
from typing import Any

import requests


class OllamaClient:
    """Deterministic JSON inference client for local Ollama models."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout: int = 300,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def generate_json(
        self,
        model: str,
        prompt: str,
        model_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:

        params = model_params or {}

        options = {
            "temperature": 0,
            "seed": 42,
            "num_predict": 1200,
            "num_ctx": 8192,
        }

        options.update(params.get("options", {}))

        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "think": params.get("think", False),
            "options": options,
        }

        started = time.perf_counter()

        response = requests.post(
            f"{self.base_url}/api/generate",
            json=payload,
            timeout=self.timeout,
        )

        response.raise_for_status()
        result = response.json()

        elapsed = time.perf_counter() - started

        return {
            "model": model,
            "response": result.get("response", ""),
            "thinking": result.get("thinking"),
            "duration_seconds": round(elapsed, 4),
            "prompt_tokens": result.get("prompt_eval_count", 0),
            "output_tokens": result.get("eval_count", 0),
            "total_duration_ns": result.get("total_duration"),
            "done_reason": result.get("done_reason"),
        }
