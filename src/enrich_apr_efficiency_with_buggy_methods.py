"""
Enrich APR-Efficiency CSV with buggy method source code from Defects4J.

This script is the second enrichment stage.

Input:
    data/apr_efficiency_enriched.csv
    defects4j-bugs.json

Output:
    data/apr_efficiency_enriched_with_methods.csv

What it does:
    1. Reads APR-Efficiency enriched CSV.
    2. Reads Defects4J Dissection metadata.
    3. For each unique (project, bug_id), checks out the buggy Defects4J version.
    4. Uses changedFiles line numbers from defects4j-bugs.json.
    5. Extracts the Java method containing the changed line.
    6. Writes the extracted method into the buggy_method column.

Run from WSL/Linux:

    cd /path/to/CS539-SyedEbadHyder

    python3 src/enrich_apr_efficiency_with_buggy_methods.py \
      --input data/apr_efficiency_enriched.csv \
      --defects4j-json /path/to/defects4j-dissection/defects4j-bugs.json \
      --output data/apr_efficiency_enriched_with_methods_debug.csv \
      --work-dir ~/defects4j_work \
      --max-bugs 1
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def log_info(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_project(value: Any) -> str:
    return str(value or "").strip()


def normalize_bug_id(value: Any) -> str:
    if value is None:
        return ""

    text = str(value).strip()
    if not text:
        return ""

    try:
        return str(int(float(text)))
    except ValueError:
        return text


def make_join_key(project: Any, bug_id: Any) -> tuple[str, str]:
    return normalize_project(project), normalize_bug_id(bug_id)


def display_path(path: Path, base_dir: Path | None = None) -> str:
    """
    Store clean paths in metadata.

    If a path is inside the current project, store it project-relative.
    If it is outside, store only the file/folder name to avoid local absolute paths.
    """
    try:
        if base_dir is not None:
            return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        pass

    return path.name


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Input CSV not found: {path}")

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def write_csv_rows(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    ensure_dir(path.parent)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_defects4j_metadata(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Defects4J JSON not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Expected defects4j-bugs.json to contain a list of bug objects.")

    return data


def build_defects4j_lookup(defects4j_rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    lookup: dict[tuple[str, str], dict[str, Any]] = {}

    for row in defects4j_rows:
        key = make_join_key(row.get("project"), row.get("bugId"))
        if key not in lookup:
            lookup[key] = row

    log_info(f"Loaded Defects4J metadata rows: {len(defects4j_rows)}")
    log_info(f"Unique Defects4J keys: {len(lookup)}")

    return lookup


def collect_changed_lines(file_meta: dict[str, Any]) -> list[int]:
    """
    Collect changed/deleted/inserted line numbers from a changedFiles entry.

    Defects4J Dissection may store:
        "changes": [[2163]]
        "deletes": [[100]]
        "inserts": [[455, 456]]

    We skip -1 because it does not refer to a concrete source line.
    """
    line_numbers: set[int] = set()

    for key in ("changes", "deletes", "inserts"):
        groups = file_meta.get(key, [])
        if not isinstance(groups, list):
            continue

        for group in groups:
            if not isinstance(group, list):
                continue

            for value in group:
                try:
                    line_no = int(value)
                except (TypeError, ValueError):
                    continue

                if line_no > 0:
                    line_numbers.add(line_no)

    return sorted(line_numbers)


def find_source_file(checkout_dir: Path, changed_file: str) -> Path | None:
    """
    Find the checked-out Java source file matching a Dissection path.

    Example changed_file:
        org/jfree/chart/plot/CategoryPlot.java

    Possible checkout path:
        source/org/jfree/chart/plot/CategoryPlot.java
    """
    normalized_suffix = changed_file.replace("\\", "/").strip()
    file_name = Path(normalized_suffix).name

    candidates = list(checkout_dir.rglob(file_name))

    for candidate in candidates:
        candidate_posix = candidate.as_posix()
        if candidate_posix.endswith(normalized_suffix):
            return candidate

    return candidates[0] if candidates else None


def remove_comments_and_strings_for_braces(line: str) -> str:
    """
    Lightweight cleanup for brace counting.

    This is a heuristic, not a full Java parser.
    """
    line = re.sub(r"//.*", "", line)
    line = re.sub(r'"(?:\\.|[^"\\])*"', '""', line)
    line = re.sub(r"'(?:\\.|[^'\\])'", "''", line)
    return line


def looks_like_method_signature(signature_text: str) -> bool:
    """
    Heuristically detect Java method or constructor signatures.
    """
    text = " ".join(signature_text.split())

    if "(" not in text or ")" not in text:
        return False

    before_paren = text.split("(", 1)[0].strip()
    tokens = before_paren.split()
    last_token = tokens[-1] if tokens else ""

    control_keywords = {
        "if",
        "for",
        "while",
        "switch",
        "catch",
        "try",
        "else",
        "do",
        "synchronized",
    }

    if last_token in control_keywords:
        return False

    if text.endswith(";"):
        return False

    if "=" in before_paren:
        return False

    method_pattern = re.compile(
        r"""
        ^
        (?:
            (?:public|protected|private|static|final|native|synchronized|abstract|default|strictfp)
            \s+
        )*
        (?:<[^>]+>\s+)?
        [\w\<\>\[\]\?,\s\.]+
        \s+
        [A-Za-z_$][\w$]*
        \s*
        \(
        """,
        re.VERBOSE,
    )

    constructor_pattern = re.compile(
        r"""
        ^
        (?:
            (?:public|protected|private)
            \s+
        )?
        [A-Z_$][\w$]*
        \s*
        \(
        """,
        re.VERBOSE,
    )

    return bool(method_pattern.search(text) or constructor_pattern.search(text))


def find_matching_brace_end(lines: list[str], open_brace_idx: int) -> int | None:
    depth = 0
    started = False

    for idx in range(open_brace_idx, len(lines)):
        clean_line = remove_comments_and_strings_for_braces(lines[idx])

        for char in clean_line:
            if char == "{":
                depth += 1
                started = True
            elif char == "}":
                depth -= 1
                if started and depth == 0:
                    return idx

    return None


def extract_method_containing_line(source_text: str, target_line_no: int) -> str:
    """
    Extract the smallest Java method-like block containing target_line_no.

    target_line_no is 1-based.
    """
    lines = source_text.splitlines()

    if target_line_no <= 0 or target_line_no > len(lines):
        return ""

    target_idx = target_line_no - 1
    candidates: list[tuple[int, int, str]] = []

    for start_idx in range(len(lines)):
        signature_lines: list[str] = []

        for lookahead_idx in range(start_idx, min(start_idx + 12, len(lines))):
            signature_lines.append(lines[lookahead_idx])
            joined = "\n".join(signature_lines)

            if ";" in joined and "{" not in joined:
                break

            if "{" not in joined:
                continue

            before_brace = joined.split("{", 1)[0]

            if not looks_like_method_signature(before_brace):
                break

            end_idx = find_matching_brace_end(lines, lookahead_idx)

            if end_idx is None:
                break

            if start_idx <= target_idx <= end_idx:
                method_text = "\n".join(lines[start_idx : end_idx + 1]).strip()
                candidates.append((start_idx, end_idx, method_text))

            break

    if not candidates:
        return ""

    candidates.sort(key=lambda item: (item[1] - item[0], item[0]))
    return candidates[0][2]


def checkout_buggy_version(
    project: str,
    bug_id: str,
    checkout_dir: Path,
    defects4j_bin: str,
    force_checkout: bool,
) -> bool:
    """
    Checkout buggy version.

    Example:
        defects4j checkout -p Chart -v 14b -w ~/defects4j_work/Chart_14b
    """
    if checkout_dir.exists():
        if force_checkout:
            shutil.rmtree(checkout_dir)
        else:
            return True

    ensure_dir(checkout_dir.parent)

    cmd = [
        defects4j_bin,
        "checkout",
        "-p",
        project,
        "-v",
        f"{bug_id}b",
        "-w",
        str(checkout_dir),
    ]

    log_info(f"Checking out {project}-{bug_id}b")

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if result.returncode != 0:
        log_info(f"Checkout failed for {project}-{bug_id}b")
        if result.stderr.strip():
            log_info(result.stderr.strip())
        elif result.stdout.strip():
            log_info(result.stdout.strip())
        return False

    return True


def extract_buggy_methods_for_bug(
    project: str,
    bug_id: str,
    meta: dict[str, Any],
    checkout_dir: Path,
) -> dict[str, Any]:
    """
    Extract method(s) for one Defects4J bug.

    Returns a dict containing:
        buggy_method
        buggy_method_found
        buggy_method_source_files
        buggy_method_count
        buggy_method_error
    """
    changed_files = meta.get("changedFiles", {})

    if not isinstance(changed_files, dict) or not changed_files:
        return {
            "buggy_method": "",
            "buggy_method_found": False,
            "buggy_method_source_files": "",
            "buggy_method_count": 0,
            "buggy_method_error": "no_changed_files",
        }

    extracted_blocks: list[str] = []
    source_files_used: set[str] = set()
    seen_methods: set[str] = set()

    for changed_file, file_meta in changed_files.items():
        if not isinstance(file_meta, dict):
            continue

        line_numbers = collect_changed_lines(file_meta)
        if not line_numbers:
            continue

        source_file = find_source_file(checkout_dir, changed_file)

        if source_file is None or not source_file.exists():
            continue

        source_text = source_file.read_text(encoding="utf-8", errors="replace")

        for line_no in line_numbers:
            method_text = extract_method_containing_line(source_text, line_no)

            if not method_text:
                continue

            method_key = f"{changed_file}:{method_text}"

            if method_key in seen_methods:
                continue

            seen_methods.add(method_key)
            source_files_used.add(changed_file)

            block = "\n".join(
                [
                    f"// Project: {project}",
                    f"// Bug ID: {bug_id}",
                    f"// File: {changed_file}",
                    f"// Changed line: {line_no}",
                    method_text,
                ]
            )

            extracted_blocks.append(block)

    if not extracted_blocks:
        return {
            "buggy_method": "",
            "buggy_method_found": False,
            "buggy_method_source_files": "",
            "buggy_method_count": 0,
            "buggy_method_error": "method_not_found",
        }

    return {
        "buggy_method": "\n\n---\n\n".join(extracted_blocks),
        "buggy_method_found": True,
        "buggy_method_source_files": json.dumps(sorted(source_files_used), ensure_ascii=False),
        "buggy_method_count": len(extracted_blocks),
        "buggy_method_error": "",
    }


def get_unique_bugs(rows: list[dict[str, str]]) -> list[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    result: list[tuple[str, str]] = []

    for row in rows:
        key = make_join_key(row.get("project"), row.get("bug_id"))
        if key not in seen:
            seen.add(key)
            result.append(key)

    return sorted(result)


def enrich_rows_with_buggy_methods(
    rows: list[dict[str, str]],
    lookup: dict[tuple[str, str], dict[str, Any]],
    work_dir: Path,
    defects4j_bin: str,
    force_checkout: bool,
    max_bugs: int | None,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    unique_bugs = get_unique_bugs(rows)

    if max_bugs is not None:
        unique_bugs = unique_bugs[:max_bugs]

    log_info(f"Unique bugs to process: {len(unique_bugs)}")

    method_cache: dict[tuple[str, str], dict[str, Any]] = {}

    for project, bug_id in unique_bugs:
        key = make_join_key(project, bug_id)
        meta = lookup.get(key)

        if meta is None:
            method_cache[key] = {
                "buggy_method": "",
                "buggy_method_found": False,
                "buggy_method_source_files": "",
                "buggy_method_count": 0,
                "buggy_method_error": "metadata_not_found",
            }
            continue

        checkout_dir = work_dir / f"{project}_{bug_id}b"

        ok = checkout_buggy_version(
            project=project,
            bug_id=bug_id,
            checkout_dir=checkout_dir,
            defects4j_bin=defects4j_bin,
            force_checkout=force_checkout,
        )

        if not ok:
            method_cache[key] = {
                "buggy_method": "",
                "buggy_method_found": False,
                "buggy_method_source_files": "",
                "buggy_method_count": 0,
                "buggy_method_error": "checkout_failed",
            }
            continue

        method_cache[key] = extract_buggy_methods_for_bug(
            project=project,
            bug_id=bug_id,
            meta=meta,
            checkout_dir=checkout_dir,
        )

        found = method_cache[key]["buggy_method_found"]
        count = method_cache[key]["buggy_method_count"]
        log_info(f"{project}-{bug_id}: buggy_method_found={found}, count={count}")

    updated_rows: list[dict[str, Any]] = []

    for row in rows:
        updated = dict(row)
        key = make_join_key(row.get("project"), row.get("bug_id"))

        info = method_cache.get(
            key,
            {
                "buggy_method": row.get("buggy_method", ""),
                "buggy_method_found": False,
                "buggy_method_source_files": "",
                "buggy_method_count": 0,
                "buggy_method_error": "not_processed",
            },
        )

        updated["buggy_method"] = info["buggy_method"]
        updated["buggy_method_found"] = str(info["buggy_method_found"])
        updated["buggy_method_source_files"] = info["buggy_method_source_files"]
        updated["buggy_method_count"] = str(info["buggy_method_count"])
        updated["buggy_method_error"] = info["buggy_method_error"]

        updated_rows.append(updated)

    return updated_rows, method_cache


def build_fieldnames(original_fieldnames: list[str]) -> list[str]:
    fieldnames = list(original_fieldnames)

    for col in [
        "buggy_method",
        "buggy_method_found",
        "buggy_method_source_files",
        "buggy_method_count",
        "buggy_method_error",
    ]:
        if col not in fieldnames:
            fieldnames.append(col)

    return fieldnames


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Enrich APR-Efficiency CSV with buggy methods from Defects4J."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/apr_efficiency_enriched.csv"),
        help="Input enriched APR-Efficiency CSV.",
    )
    parser.add_argument(
        "--defects4j-json",
        type=Path,
        required=True,
        help="Path to defects4j-bugs.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/apr_efficiency_enriched_with_methods.csv"),
        help="Output CSV with buggy_method filled.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("~/defects4j_work").expanduser(),
        help="Directory for cached Defects4J checkouts.",
    )
    parser.add_argument(
        "--defects4j-bin",
        default="defects4j",
        help="Defects4J executable name/path.",
    )
    parser.add_argument(
        "--force-checkout",
        action="store_true",
        help="Delete and recreate existing checkout directories.",
    )
    parser.add_argument(
        "--max-bugs",
        type=int,
        default=None,
        help="Debug option: process only the first N unique bugs.",
    )
    args = parser.parse_args()

    project_root = Path.cwd().resolve()

    input_csv = args.input.resolve()
    defects4j_json_path = args.defects4j_json.resolve()
    output_csv = args.output.resolve()
    work_dir = args.work_dir.expanduser().resolve()

    log_info(f"Input CSV: {input_csv}")
    log_info(f"Defects4J JSON: {defects4j_json_path}")
    log_info(f"Output CSV: {output_csv}")
    log_info(f"Checkout work dir: {work_dir}")

    rows = read_csv_rows(input_csv)

    if not rows:
        raise ValueError("Input CSV is empty.")

    original_fieldnames = list(rows[0].keys())

    required_columns = {"patch_id", "patch", "label", "project", "bug_id"}
    missing = required_columns - set(original_fieldnames)

    if missing:
        raise ValueError(f"Input CSV missing required columns: {sorted(missing)}")

    defects4j_rows = load_defects4j_metadata(defects4j_json_path)
    lookup = build_defects4j_lookup(defects4j_rows)

    updated_rows, method_cache = enrich_rows_with_buggy_methods(
        rows=rows,
        lookup=lookup,
        work_dir=work_dir,
        defects4j_bin=args.defects4j_bin,
        force_checkout=args.force_checkout,
        max_bugs=args.max_bugs,
    )

    fieldnames = build_fieldnames(original_fieldnames)
    write_csv_rows(output_csv, updated_rows, fieldnames)

    total_rows = len(updated_rows)
    rows_with_methods = sum(row.get("buggy_method_found") == "True" for row in updated_rows)
    rows_without_methods = total_rows - rows_with_methods

    unique_bugs_total = len(method_cache)
    unique_bugs_with_methods = sum(
        bool(info.get("buggy_method_found")) for info in method_cache.values()
    )
    unique_bugs_without_methods = unique_bugs_total - unique_bugs_with_methods

    label_distribution: dict[str, int] = {}
    for row in updated_rows:
        label = row.get("label", "")
        label_distribution[label] = label_distribution.get(label, 0) + 1

    metadata = {
        "created_at_utc": now_utc_iso(),
        "input_csv": display_path(input_csv, project_root),
        "defects4j_json": defects4j_json_path.name,
        "output_csv": display_path(output_csv, project_root),
        "work_dir": display_path(work_dir, project_root),
        "total_rows": total_rows,
        "label_distribution": label_distribution,
        "rows_with_buggy_method": rows_with_methods,
        "rows_without_buggy_method": rows_without_methods,
        "unique_bugs_processed": unique_bugs_total,
        "unique_bugs_with_buggy_method": unique_bugs_with_methods,
        "unique_bugs_without_buggy_method": unique_bugs_without_methods,
        "max_bugs": args.max_bugs,
        "columns": fieldnames,
        "notes": {
            "buggy_method": "Extracted from Defects4J buggy checkouts using changedFiles line metadata.",
            "buggy_method_found": "True when at least one method was extracted for the bug.",
            "passing_tests": "Not extracted by this script.",
        },
    }

    metadata_path = output_csv.with_suffix(".metadata.json")
    write_json(metadata_path, metadata)

    print("\n=== APR-Efficiency Buggy Method Enrichment Complete ===")
    print(f"Output CSV: {output_csv}")
    print(f"Metadata: {metadata_path}")
    print(f"Total rows: {total_rows}")
    print(f"Rows with buggy_method: {rows_with_methods}")
    print(f"Rows without buggy_method: {rows_without_methods}")
    print(f"Unique bugs with buggy_method: {unique_bugs_with_methods}/{unique_bugs_total}")


if __name__ == "__main__":
    main()