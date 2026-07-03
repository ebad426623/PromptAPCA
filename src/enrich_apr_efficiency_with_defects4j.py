"""
Enrich APR-Efficiency dataset with Defects4J Dissection metadata.

Reads the APR-Efficiency raw CSV produced by prepare_apr_efficiency.py,
joins it with defects4j-bugs.json using (project, bug_id), and writes an
enriched CSV for APCA prompt experiments.

Important:
    - The `patch` column remains the APR-generated candidate patch.
    - The Defects4J Dissection `diff` is stored separately as `developer_diff`.
    - Defects4J Dissection does not provide passing tests or full buggy methods,
      so `passing_tests` and `buggy_method` are created as empty columns for now.

Usage:
    python src/enrich_apr_efficiency_with_defects4j.py \
        --input data/apr_efficiency_raw.csv \
        --defects4j-json path/to/defects4j-bugs.json \
        --output data/apr_efficiency_enriched.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from utils import ensure_dir, log_info, write_json


def normalize_project(value: Any) -> str:
    """Normalize project names for reliable joining."""
    return str(value or "").strip()


def normalize_bug_id(value: Any) -> str:
    """Normalize bug ids so CSV ints/floats and JSON ints match cleanly."""
    if value is None:
        return ""

    text = str(value).strip()
    if not text:
        return ""

    # Handles cases where pandas reads bug_id as 14.0 instead of 14.
    try:
        return str(int(float(text)))
    except ValueError:
        return text


def make_join_key(project: Any, bug_id: Any) -> tuple[str, str]:
    """Build the join key used between APR-Efficiency and Defects4J Dissection."""
    return normalize_project(project), normalize_bug_id(bug_id)


def display_path(path: Path, base_dir: Path | None = None) -> str:
    """
    Return a clean path string for metadata files.

    If possible, returns a project-relative path. If the file is outside the
    project directory, returns only the file name to avoid storing local absolute
    paths such as C:\\Users\\...
    """
    try:
        if base_dir is not None:
            return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        pass

    return path.name


def load_defects4j_metadata(defects4j_json_path: Path) -> list[dict[str, Any]]:
    """Load defects4j-bugs.json."""
    if not defects4j_json_path.exists():
        raise FileNotFoundError(f"Defects4J JSON not found: {defects4j_json_path}")

    with defects4j_json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Expected defects4j-bugs.json to contain a list of bug objects.")

    return data


def build_defects4j_lookup(defects4j_rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """
    Build lookup from (project, bug_id) to Defects4J metadata row.

    Expected Defects4J fields:
        project, bugId, failingTests, changedFiles, diff, repairActions,
        repairPatterns, revisionId, program, metrics, observations
    """
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    duplicate_keys: set[tuple[str, str]] = set()

    for row in defects4j_rows:
        key = make_join_key(row.get("project"), row.get("bugId"))

        if key in lookup:
            duplicate_keys.add(key)
            continue

        lookup[key] = row

    if duplicate_keys:
        log_info(f"Warning: found {len(duplicate_keys)} duplicate Defects4J keys. Kept first occurrence.")

    log_info(f"Loaded Defects4J metadata rows: {len(defects4j_rows)}")
    log_info(f"Unique Defects4J join keys: {len(lookup)}")

    return lookup


def format_failing_tests(failing_tests: Any) -> str:
    """
    Convert failingTests list into readable text for prompting.

    Example output:
        Failing Test 1:
        Class: ...
        Method: ...
        Error: ...
        Message: ...
    """
    if not isinstance(failing_tests, list) or not failing_tests:
        return ""

    blocks: list[str] = []

    for idx, test in enumerate(failing_tests, start=1):
        if not isinstance(test, dict):
            continue

        class_name = str(test.get("className", "") or "").strip()
        method_name = str(test.get("methodName", "") or "").strip()
        error = str(test.get("error", "") or "").strip()
        message = str(test.get("message", "") or "").strip()

        block_lines = [f"Failing Test {idx}:"]

        if class_name:
            block_lines.append(f"Class: {class_name}")
        if method_name:
            block_lines.append(f"Method: {method_name}")
        if error:
            block_lines.append(f"Error: {error}")
        if message:
            block_lines.append(f"Message: {message}")

        blocks.append("\n".join(block_lines))

    return "\n\n".join(blocks)


def format_error_message(failing_tests: Any) -> str:
    """
    Build compact error/message text from failingTests.

    This is useful because the prompt builder already supports a separate
    `error_message` field.
    """
    if not isinstance(failing_tests, list) or not failing_tests:
        return ""

    messages: list[str] = []

    for test in failing_tests:
        if not isinstance(test, dict):
            continue

        method_name = str(test.get("methodName", "") or "").strip()
        error = str(test.get("error", "") or "").strip()
        message = str(test.get("message", "") or "").strip()

        pieces = []
        if method_name:
            pieces.append(f"method={method_name}")
        if error:
            pieces.append(f"error={error}")
        if message:
            pieces.append(f"message={message}")

        if pieces:
            messages.append("; ".join(pieces))

    return "\n".join(messages)


def json_dumps_safe(value: Any) -> str:
    """Store structured metadata safely as JSON text inside CSV cells."""
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False)


def enrich_row(row: pd.Series, lookup: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    """
    Enrich one APR-Efficiency row with matching Defects4J metadata.

    The match is many APR patches -> one Defects4J bug metadata row.
    """
    row_dict = row.to_dict()
    key = make_join_key(row_dict.get("project"), row_dict.get("bug_id"))
    meta = lookup.get(key)

    # Always create these columns so downstream prompt code does not break.
    enrichment = {
        "metadata_found": False,
        "failing_test": "",
        "error_message": "",
        "failing_tests_json": "",
        "changed_files": "",
        "developer_diff": "",
        "repair_actions": "",
        "repair_patterns": "",
        "revision_id": "",
        "program": "",
        "bug_metrics": "",
        "observations": "",
        "buggy_method": "",
        "passing_tests": "",
    }

    if meta is None:
        row_dict.update(enrichment)
        return row_dict

    failing_tests = meta.get("failingTests", [])
    changed_files = list((meta.get("changedFiles") or {}).keys())

    enrichment.update(
        {
            "metadata_found": True,
            "failing_test": format_failing_tests(failing_tests),
            "error_message": format_error_message(failing_tests),
            "failing_tests_json": json_dumps_safe(failing_tests),
            "changed_files": json_dumps_safe(changed_files),
            "developer_diff": str(meta.get("diff", "") or ""),
            "repair_actions": json_dumps_safe(meta.get("repairActions", [])),
            "repair_patterns": json_dumps_safe(meta.get("repairPatterns", [])),
            "revision_id": str(meta.get("revisionId", "") or ""),
            "program": str(meta.get("program", "") or ""),
            "bug_metrics": json_dumps_safe(meta.get("metrics", {})),
            "observations": str(meta.get("observations", "") or ""),
            # Not available directly in Defects4J Dissection.
            "buggy_method": "",
            "passing_tests": "",
        }
    )

    row_dict.update(enrichment)
    return row_dict


def enrich_apr_efficiency_csv(
    input_csv: Path,
    defects4j_json_path: Path,
) -> pd.DataFrame:
    """Read raw APR-Efficiency CSV and return enriched DataFrame."""
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    raw_df = pd.read_csv(input_csv)
    required_columns = {"patch_id", "patch", "label", "project", "bug_id"}

    missing = required_columns - set(raw_df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {sorted(missing)}")

    log_info(f"Loaded APR-Efficiency rows: {len(raw_df)}")
    log_info(f"Input columns: {list(raw_df.columns)}")

    defects4j_rows = load_defects4j_metadata(defects4j_json_path)
    lookup = build_defects4j_lookup(defects4j_rows)

    enriched_rows = [enrich_row(row, lookup) for _, row in raw_df.iterrows()]
    enriched_df = pd.DataFrame(enriched_rows)

    found_count = int(enriched_df["metadata_found"].sum())
    missing_count = int(len(enriched_df) - found_count)

    log_info(f"Metadata matches found: {found_count}")
    log_info(f"Metadata matches missing: {missing_count}")

    if missing_count > 0:
        missing_keys = (
            enriched_df[~enriched_df["metadata_found"]][["project", "bug_id"]]
            .drop_duplicates()
            .sort_values(["project", "bug_id"])
        )
        log_info(f"Unique missing project/bug_id pairs: {len(missing_keys)}")

    return enriched_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Enrich APR-Efficiency CSV with Defects4J Dissection metadata."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/apr_efficiency_raw.csv"),
        help="Input APR-Efficiency raw CSV path.",
    )
    parser.add_argument(
        "--defects4j-json",
        type=Path,
        required=True,
        help="Path to defects4j-bugs.json from defects4j-dissection.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/apr_efficiency_enriched.csv"),
        help="Output enriched CSV path.",
    )
    args = parser.parse_args()

    project_root = Path.cwd().resolve()

    input_csv = args.input.resolve()
    defects4j_json_path = args.defects4j_json.resolve()
    output_path = args.output.resolve()

    log_info(f"Input APR-Efficiency CSV: {input_csv}")
    log_info(f"Defects4J JSON: {defects4j_json_path}")
    log_info(f"Output enriched CSV: {output_path}")

    enriched_df = enrich_apr_efficiency_csv(
        input_csv=input_csv,
        defects4j_json_path=defects4j_json_path,
    )

    ensure_dir(output_path.parent)
    enriched_df.to_csv(output_path, index=False)

    label_counts = enriched_df["label"].value_counts().to_dict()
    metadata_found_count = int(enriched_df["metadata_found"].sum())
    metadata_missing_count = int(len(enriched_df) - metadata_found_count)

    metadata = {
        "input_csv": display_path(input_csv, project_root),
        "defects4j_json": defects4j_json_path.name,
        "output_csv": display_path(output_path, project_root),
        "total_rows": int(len(enriched_df)),
        "label_distribution": {str(k): int(v) for k, v in label_counts.items()},
        "metadata_found": metadata_found_count,
        "metadata_missing": metadata_missing_count,
        "columns": enriched_df.columns.tolist(),
        "notes": {
            "patch": "APR-generated candidate patch from APR-Efficiency.",
            "developer_diff": "Human/developer patch from Defects4J Dissection; not the candidate APR patch.",
            "buggy_method": "Empty because Defects4J Dissection does not directly provide full buggy method source.",
            "passing_tests": "Empty because Defects4J Dissection does not provide passing tests.",
        },
    }

    metadata_path = output_path.with_suffix(".metadata.json")
    write_json(metadata_path, metadata)

    print("\n=== APR-Efficiency Dataset Enriched ===")
    print(f"Output CSV: {output_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Total rows: {len(enriched_df)}")
    print(f"Label distribution: {label_counts}")
    print(f"Metadata found: {metadata_found_count}")
    print(f"Metadata missing: {metadata_missing_count}")


if __name__ == "__main__":
    main()