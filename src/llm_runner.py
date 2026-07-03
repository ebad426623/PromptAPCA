from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import ollama


DEFAULT_MODEL_NAME = "qwen2.5-coder:7b"


@dataclass
class LLMResult:
    raw_text: str
    latency_seconds: float
    success: bool
    model_name: str
    error: str | None
    attempt_count: int
    response_metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_model(
    prompt: str,
    model_name: str = DEFAULT_MODEL_NAME,
    temperature: float = 0.0,
    num_predict: int | None = None,
    max_retries: int = 2,
    retry_delay_seconds: float = 1.0,
) -> LLMResult:
    last_error: str | None = None
    total_attempts = max_retries + 1

    for attempt in range(1, total_attempts + 1):
        started_at = time.perf_counter()
        try:
            options: dict[str, Any] = {"temperature": temperature}
            if num_predict is not None:
                options["num_predict"] = num_predict

            response = ollama.chat(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                options=options,
            )
            latency = time.perf_counter() - started_at
            raw_text = response.get("message", {}).get("content", "")
            metadata = {
                "done": response.get("done"),
                "done_reason": response.get("done_reason"),
                "eval_count": response.get("eval_count"),
                "prompt_eval_count": response.get("prompt_eval_count"),
                "total_duration": response.get("total_duration"),
            }
            return LLMResult(
                raw_text=raw_text,
                latency_seconds=latency,
                success=True,
                model_name=model_name,
                error=None,
                attempt_count=attempt,
                response_metadata=metadata,
            )
        except Exception as exc:  # pragma: no cover - depends on runtime env
            latency = time.perf_counter() - started_at
            last_error = str(exc)
            if attempt < total_attempts:
                time.sleep(retry_delay_seconds)
                continue
            return LLMResult(
                raw_text="",
                latency_seconds=latency,
                success=False,
                model_name=model_name,
                error=last_error,
                attempt_count=attempt,
                response_metadata={},
            )

    return LLMResult(
        raw_text="",
        latency_seconds=0.0,
        success=False,
        model_name=model_name,
        error=last_error or "unknown_error",
        attempt_count=total_attempts,
        response_metadata={},
    )


def query_model(prompt: str, model_name: str = DEFAULT_MODEL_NAME) -> str:
    """Backward-compatible helper used by the toy pipeline."""
    return run_model(prompt=prompt, model_name=model_name).raw_text
