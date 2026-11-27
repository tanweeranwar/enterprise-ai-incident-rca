from __future__ import annotations

import os
import time
from typing import Any

from openai import OpenAI


class GroqClient:
    """Groq inference client compatible with the OllamaClient interface."""

    def __init__(self, timeout: int = 300):
        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not configured in the environment."
            )

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
            timeout=timeout,
        )

    def generate_json(
        self,
        model: str,
        prompt: str,
        model_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:

        params = model_params or {}
        options = params.get("options", {})

        started = time.perf_counter()

        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=options.get("temperature", 0),
            seed=options.get("seed", 42),
            max_completion_tokens=options.get("num_predict", 1200),
            response_format={"type": "json_object"},
            extra_body={
                "reasoning_effort": "low",
                "reasoning_format": "hidden",
            },
        )

        elapsed = time.perf_counter() - started

        choice = response.choices[0]
        usage = response.usage

        return {
            "model": model,
            "response": choice.message.content or "",
            "thinking": None,
            "duration_seconds": round(elapsed, 4),
            "prompt_tokens": usage.prompt_tokens if usage else 0,
            "output_tokens": usage.completion_tokens if usage else 0,
            "total_duration_ns": None,
            "done_reason": choice.finish_reason,
        }
