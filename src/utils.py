from __future__ import annotations

import json
import re
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


VALID_LABELS = {"correct", "overfitting"}
OPTIONAL_COLUMNS = [
    "failing_test",
    "error_message",
    "buggy_method",
    "passing_tests",
    "project",
    "apr_tool",
]


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_run_id(prefix: str = "run") -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{timestamp}"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_base_dirs(project_root: Path) -> None:
    for rel in [
        "configs",
        "data",
        "outputs",
    ]:
        ensure_dir(project_root / rel)


def ensure_output_dirs(project_root: Path, output_dir: Path) -> None:
    ensure_dir(project_root / output_dir / "responses")
    ensure_dir(project_root / output_dir / "run_logs")
    ensure_dir(project_root / output_dir / "metrics")
    ensure_dir(project_root / output_dir / "analysis")


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_label(label: Any) -> str:
    text = str(label or "").strip().lower()
    if text in {"correct"}:
        return "correct"
    if text in {"overfitting"}:
        return "overfitting"
    return "unknown"


def _read_patch_from_source_path(source_path: Any) -> str:
    if source_path is None:
        return ""

    folder = Path(str(source_path).strip())
    if not str(folder):
        return ""

    src_patch = folder / "src.patch"
    if src_patch.exists():
        return src_patch.read_text(encoding="utf-8", errors="replace")

    return ""


def _load_dataset_from_s2_dir(dataset_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for label in ("correct", "overfitting"):
        label_dir = dataset_dir / label

        if not label_dir.exists():
            continue

        for sample_dir in sorted([p for p in label_dir.iterdir() if p.is_dir()]):
            patch_file = sample_dir / "src.patch"

            if not patch_file.exists():
                continue

            patch_text = patch_file.read_text(encoding="utf-8", errors="replace")

            rows.append(
                {
                    "patch_id": sample_dir.name,
                    "patch": patch_text,
                    "label": label,
                }
            )

    return pd.DataFrame(rows)


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    if dataset_path.is_dir():
        df = _load_dataset_from_s2_dir(dataset_path)
    else:
        df = pd.read_csv(dataset_path)

    rename_map = {}

    if "id" in df.columns and "patch_id" not in df.columns:
        rename_map["id"] = "patch_id"

    if "sample_id" in df.columns and "patch_id" not in df.columns:
        rename_map["sample_id"] = "patch_id"

    if rename_map:
        df = df.rename(columns=rename_map)

    # Support manifest-style datasets that provide source paths but not patch text.
    if "patch" not in df.columns and "source_path" in df.columns:
        df["patch"] = df["source_path"].apply(_read_patch_from_source_path)

    required = {"patch_id", "patch", "label"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df["label"] = df["label"].apply(normalize_label)
    unknown_count = int((df["label"] == "unknown").sum())

    if unknown_count > 0:
        raise ValueError(
            f"Dataset contains {unknown_count} rows with unsupported labels. "
            "Expected labels are: correct / overfitting."
        )

    # Ensure optional context columns exist for downstream code paths.
    for col in OPTIONAL_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    return df


def resolve_path(path_like: str | Path, root: Path) -> Path:
    path = Path(path_like)

    if path.is_absolute():
        return path

    return (root / path).resolve()


def sanitize_filename(value: Any) -> str:
    text = str(value or "unknown").strip()

    if not text:
        text = "unknown"

    text = re.sub(r'[<>:"/\\|?*\x00-\x1F]', "_", text)

    return text[:120]


def log_info(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")


def required_columns_for_content(content_config: str) -> set[str]:
    mapping = {
        # Single-source configs
        "patch_only": {"patch"},
        "failing_test_only": {"failing_test"},
        "buggy_method_only": {"buggy_method"},
        "passing_tests_only": {"passing_tests"},

        # Pairwise configs
        "patch_failing_test": {"patch", "failing_test"},
        "patch_buggy_method": {"patch", "buggy_method"},
        "patch_passing_tests": {"patch", "passing_tests"},
        "failing_test_buggy_method": {"failing_test", "buggy_method"},
        "failing_test_passing_tests": {"failing_test", "passing_tests"},
        "buggy_method_passing_tests": {"buggy_method", "passing_tests"},

        # Larger context configs
        "patch_failing_test_buggy_method": {
            "patch",
            "failing_test",
            "buggy_method",
        },
        "patch_failing_test_passing_tests": {
            "patch",
            "failing_test",
            "passing_tests",
        },
        "patch_buggy_method_passing_tests": {
            "patch",
            "buggy_method",
            "passing_tests",
        },
        "patch_failing_test_buggy_method_passing_tests": {
            "patch",
            "failing_test",
            "buggy_method",
            "passing_tests",
        },
    }

    if content_config not in mapping:
        raise ValueError(f"Unknown content config: {content_config}")

    return mapping[content_config]


def validate_dataset_for_content(df: pd.DataFrame, content_config: str) -> None:
    required = required_columns_for_content(content_config)
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns for {content_config}: {missing}")


def summarize_missing_context(df: pd.DataFrame, columns: set[str]) -> dict[str, int]:
    summary: dict[str, int] = {}

    for col in columns:
        if col in df.columns:
            missing_count = int(
                df[col].isna().sum()
                + (df[col].astype(str).str.strip() == "").sum()
            )
        else:
            missing_count = len(df)

        summary[col] = missing_count

    return summary


def set_random_seed(seed: int) -> None:
    random.seed(seed)