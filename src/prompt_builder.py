from __future__ import annotations

from typing import Any, Iterable, Mapping


CONTENT_CONFIGS = {
    # Single-source configs
    "patch_only",
    "failing_test_only",
    "buggy_method_only",
    "passing_tests_only",

    # Pairwise configs
    "patch_failing_test",
    "patch_buggy_method",
    "patch_passing_tests",
    "failing_test_buggy_method",
    "failing_test_passing_tests",
    "buggy_method_passing_tests",

    # Larger context configs
    "patch_failing_test_buggy_method",
    "patch_failing_test_passing_tests",
    "patch_buggy_method_passing_tests",
    "patch_failing_test_buggy_method_passing_tests",
}

STRATEGY_CONFIGS = {"zero_shot", "few_shot", "cot"}


CONTENT_FIELDS = {
    "patch_only": ("patch",),
    "failing_test_only": ("failing_test",),
    "buggy_method_only": ("buggy_method",),
    "passing_tests_only": ("passing_tests",),

    "patch_failing_test": ("patch", "failing_test"),
    "patch_buggy_method": ("patch", "buggy_method"),
    "patch_passing_tests": ("patch", "passing_tests"),
    "failing_test_buggy_method": ("failing_test", "buggy_method"),
    "failing_test_passing_tests": ("failing_test", "passing_tests"),
    "buggy_method_passing_tests": ("buggy_method", "passing_tests"),

    "patch_failing_test_buggy_method": ("patch", "failing_test", "buggy_method"),
    "patch_failing_test_passing_tests": ("patch", "failing_test", "passing_tests"),
    "patch_buggy_method_passing_tests": ("patch", "buggy_method", "passing_tests"),
    "patch_failing_test_buggy_method_passing_tests": (
        "patch",
        "failing_test",
        "buggy_method",
        "passing_tests",
    ),
}


FIELD_TITLES = {
    "patch": "Patch Diff",
    "failing_test": "Failing Test",
    "error_message": "Error Message",
    "buggy_method": "Buggy Method",
    "passing_tests": "Passing Tests",
}


def _safe_value(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none"}:
        return ""
    return text


def _append_section(parts: list[str], title: str, content: str) -> None:
    parts.extend(["", f"{title}:", content or "[MISSING]"])


def _build_case_context(row: Mapping[str, Any], content_config: str, title: str = "Target Case") -> str:
    if content_config not in CONTENT_FIELDS:
        raise ValueError(f"Unknown content config: {content_config}")

    patch = _safe_value(row.get("patch", ""))
    failing_test = _safe_value(row.get("failing_test", ""))
    error_message = _safe_value(row.get("error_message", ""))
    buggy_method = _safe_value(row.get("buggy_method", ""))
    passing_tests = _safe_value(row.get("passing_tests", ""))

    values = {
        "patch": patch,
        "failing_test": failing_test,
        "buggy_method": buggy_method,
        "passing_tests": passing_tests,
    }

    parts = [f"### {title}"]

    for field_name in CONTENT_FIELDS[content_config]:
        _append_section(
            parts=parts,
            title=FIELD_TITLES[field_name],
            content=values[field_name],
        )

        # Attach the error message only when failing-test information is included.
        if field_name == "failing_test" and error_message:
            _append_section(
                parts=parts,
                title=FIELD_TITLES["error_message"],
                content=error_message,
            )

    return "\n".join(parts)


def _build_strategy_instruction(strategy_config: str) -> str:
    if strategy_config == "zero_shot":
        return (
            "Task: Based only on the provided information, decide whether the "
            "corresponding APR patch is CORRECT or OVERFITTING."
        )
    if strategy_config == "few_shot":
        return (
            "Use the labeled examples as guidance, then classify the target case "
            "based only on the provided information."
        )
    if strategy_config == "cot":
        return (
            "Reason step by step in the `reasoning` field based only on the provided information: "
            "consider bug root cause, whether the patch only fixes symptoms, "
            "and whether it likely generalizes."
        )
    raise ValueError(f"Unknown strategy config: {strategy_config}")


def _json_output_instruction(cot: bool) -> str:
    reasoning_note = (
        "Provide concise reasoning."
        if not cot
        else "Provide step-by-step reasoning that explains your decision."
    )
    return (
        "Output format requirements:\n"
        "1. Return ONLY valid JSON (no markdown, no extra prose).\n"
        '2. Use this exact schema: {"label": "CORRECT|OVERFITTING", "reasoning": "text"}\n'
        "3. `label` must be either CORRECT or OVERFITTING.\n"
        f"4. {reasoning_note}"
    )


def _build_few_shot_block(
    few_shot_examples: Iterable[Mapping[str, Any]],
    content_config: str,
) -> str:
    blocks = []
    for idx, ex in enumerate(few_shot_examples, start=1):
        label = _safe_value(ex.get("label", "")).upper()
        label = "CORRECT" if label == "CORRECT" else "OVERFITTING"
        example_context = _build_case_context(ex, content_config=content_config, title=f"Example {idx}")
        blocks.append(
            "\n".join(
                [
                    example_context,
                    "Example Output:",
                    f'{{"label": "{label}", "reasoning": "Brief explanation."}}',
                ]
            )
        )
    return "\n\n".join(blocks)


def build_prompt(
    row: Mapping[str, Any],
    content_config: str = "patch_only",
    strategy_config: str = "zero_shot",
    few_shot_examples: Iterable[Mapping[str, Any]] | None = None,
    config: str | None = None,
) -> str:
    """
    Build a deterministic APCA classification prompt.

    `config` is kept for backward compatibility with the old toy pipeline.
    """
    if config and content_config == "patch_only":
        content_config = config

    if content_config not in CONTENT_CONFIGS:
        raise ValueError(f"Unknown content config: {content_config}")
    if strategy_config not in STRATEGY_CONFIGS:
        raise ValueError(f"Unknown strategy config: {strategy_config}")

    header = (
        "You are an expert in Automated Program Repair (APR).\n"
        "Classify whether the corresponding candidate patch is a genuine fix or an overfitting patch.\n"
        "Use only the information shown in this prompt.\n"
        "Definitions:\n"
        "- CORRECT: patch fixes the root cause and generalizes.\n"
        "- OVERFITTING: patch only satisfies limited tests without a true fix."
    )
    target_case = _build_case_context(row, content_config=content_config, title="Target Case")

    if strategy_config == "zero_shot":
        return "\n\n".join(
            [
                header,
                _build_strategy_instruction(strategy_config),
                target_case,
                _json_output_instruction(cot=False),
            ]
        )

    if strategy_config == "few_shot":
        if few_shot_examples is None:
            raise ValueError("few_shot_examples must be provided when strategy_config='few_shot'")
        examples_block = _build_few_shot_block(few_shot_examples, content_config=content_config)
        return "\n\n".join(
            [
                header,
                _build_strategy_instruction(strategy_config),
                examples_block,
                "Now classify the next case.",
                target_case,
                _json_output_instruction(cot=False),
            ]
        )

    return "\n\n".join(
        [
            header,
            _build_strategy_instruction(strategy_config),
            target_case,
            _json_output_instruction(cot=True),
        ]
    )