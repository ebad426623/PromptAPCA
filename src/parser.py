from __future__ import annotations

import json
import ast
import re
from dataclasses import asdict, dataclass
from typing import Any


VALID_LABELS = {"correct", "overfitting"}


@dataclass
class ParseResult:
    parsed_label: str
    reasoning: str
    parse_success: bool
    parse_mode: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_label(label: str | None) -> str:
    if not label:
        return "unknown"
    text = label.strip().lower()
    text = text.replace("-", "_").replace(" ", "_")
    if "correct" == text:
        return "correct"
    if "overfitting" == text:
        return "overfitting"
    if text in {"over_fit", "overfit"}:
        return "overfitting"
    return "unknown"


def _validate_json_payload(payload: dict[str, Any]) -> ParseResult:
    label = _normalize_label(str(payload.get("label", "")))
    reasoning = str(payload.get("reasoning", "")).strip()
    if label in VALID_LABELS:
        return ParseResult(
            parsed_label=label,
            reasoning=reasoning,
            parse_success=True,
            parse_mode="json",
        )
    return ParseResult(
        parsed_label="unknown",
        reasoning=reasoning,
        parse_success=False,
        parse_mode="json_invalid_label",
    )


def _extract_json_object(text: str) -> dict[str, Any] | None:
    normalized = (
        text.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    ).strip()

    fenced_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", normalized, flags=re.IGNORECASE)
    if fenced_match:
        normalized = fenced_match.group(1).strip()

    try:
        payload = json.loads(normalized)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass

    # Recover JSON when model surrounds it with prose.
    match = re.search(r"\{[\s\S]*\}", normalized)
    if not match:
        return None
    candidate = match.group(0).strip()

    # Relaxed cleanup: remove trailing commas before braces/brackets.
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
    try:
        payload = json.loads(candidate)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass

    # Last-chance fallback for Python-like dict outputs.
    try:
        py_payload = ast.literal_eval(candidate)
        if isinstance(py_payload, dict):
            return {str(k): v for k, v in py_payload.items()}
    except (SyntaxError, ValueError):
        return None
    return None


def parse_model_response(response_text: str) -> ParseResult:
    text = (response_text or "").strip()
    if not text:
        return ParseResult("unknown", "", False, "empty")

    payload = _extract_json_object(text)
    if payload is not None:
        if "label" not in payload:
            for candidate_key in ("prediction", "predicted_label", "final_label"):
                if candidate_key in payload:
                    payload["label"] = payload[candidate_key]
                    break
        if "reasoning" not in payload:
            for candidate_key in ("explanation", "rationale", "analysis"):
                if candidate_key in payload:
                    payload["reasoning"] = payload[candidate_key]
                    break
        return _validate_json_payload(payload)

    label_match = re.search(
        r"(?:final\s+label|predicted\s+label|label)\s*[:=]\s*['\"]?([A-Za-z_\-\s]+)",
        text,
        flags=re.IGNORECASE,
    )
    if label_match:
        label = _normalize_label(label_match.group(1))
        if label in VALID_LABELS:
            reasoning_match = re.search(
                r"reasoning\s*[:=]\s*['\"]?([\s\S]+)",
                text,
                flags=re.IGNORECASE,
            )
            reasoning = reasoning_match.group(1).strip().strip("\"'") if reasoning_match else ""
            return ParseResult(label, reasoning, True, "regex_label")

    upper = text.upper()
    has_correct = "CORRECT" in upper
    has_overfitting = "OVERFITTING" in upper
    if has_correct and not has_overfitting:
        return ParseResult("correct", "", True, "keyword")
    if has_overfitting and not has_correct:
        return ParseResult("overfitting", "", True, "keyword")

    return ParseResult("unknown", text[:1000], False, "unparsed")


def parse_label(response_text: str) -> str:
    """Backward-compatible helper used by the toy pipeline."""
    return parse_model_response(response_text).parsed_label
