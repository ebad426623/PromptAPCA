"""
Enrich APR-Efficiency dataset with selected passing test methods.

This is the final enrichment stage.

Input:
    data/apr_efficiency_enriched_with_methods.csv

Output:
    data/apr_efficiency_enriched_complete.csv

Idea:
    Defects4J exports all test classes with:
        defects4j export -p tests.all

    Defects4J exports triggering failing test methods with:
        defects4j export -p tests.trigger

    We compute:
        candidate passing classes = tests.all - failing test classes

    Then we sample a few candidate passing classes and extract real test method
    source code from their Java files.

Run from WSL/Linux:

    cd /path/to/CS539-SyedEbadHyder

    python3 src/enrich_apr_efficiency_with_passing_tests.py \
      --input data/apr_efficiency_enriched_with_methods.csv \
      --output data/apr_efficiency_enriched_complete_debug.csv \
      --work-dir ~/defects4j_work \
      --max-bugs 1
"""

from __future__ import annotations

import argparse
import csv
import json
import random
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
    try:
        if base_dir is not None:
            return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        pass

    return path.name


def read_csv_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    if not path.exists():
        raise FileNotFoundError(f"Input CSV not found: {path}")

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])

    return rows, fieldnames


def write_csv_rows(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    ensure_dir(path.parent)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def remove_comments_and_strings_for_braces(line: str) -> str:
    line = re.sub(r"//.*", "", line)
    line = re.sub(r'"(?:\\.|[^"\\])*"', '""', line)
    line = re.sub(r"'(?:\\.|[^'\\])'", "''", line)
    return line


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


def looks_like_test_method_signature(signature_text: str) -> bool:
    """
    Detect old JUnit style:
        public void testSomething() {

    Also allows annotation-based methods if @Test appears in the nearby prefix.
    """
    text = " ".join(signature_text.split())

    if "(" not in text or ")" not in text:
        return False

    if text.endswith(";"):
        return False

    old_junit_pattern = re.compile(
        r"""
        (?:
            public|protected|private
        )?
        \s*
        void
        \s+
        test[A-Za-z0-9_$]*
        \s*
        \(
        """,
        re.VERBOSE,
    )

    annotated_pattern = re.compile(
        r"""
        (?:
            public|protected|private
        )?
        \s*
        void
        \s+
        [A-Za-z_$][\w$]*
        \s*
        \(
        """,
        re.VERBOSE,
    )

    if old_junit_pattern.search(text):
        return True

    if "@Test" in signature_text and annotated_pattern.search(text):
        return True

    return False


def find_javadoc_start(lines: list[str], method_start_idx: int) -> int:
    """
    If a Javadoc block is immediately above the method, return its start index.
    Otherwise return method_start_idx.
    """
    i = method_start_idx - 1

    # Skip blank lines immediately above method.
    while i >= 0 and not lines[i].strip():
        i -= 1

    # If the previous non-empty line ends a block comment, walk up to its start.
    if i >= 0 and lines[i].strip().endswith("*/"):
        while i >= 0:
            if lines[i].strip().startswith("/**") or lines[i].strip().startswith("/*"):
                return i
            i -= 1

    return method_start_idx


def extract_test_methods(source_text: str) -> list[dict[str, str]]:
    """
    Extract test method blocks from a Java test file.

    Supports:
        public void testX() { ... }
        @Test
        public void x() { ... }

    This version avoids accidentally including the closing brace of the previous method.
    """
    lines = source_text.splitlines()
    methods: list[dict[str, str]] = []

    for start_idx in range(len(lines)):
        signature_lines: list[str] = []

        # Include annotation lines directly above the method signature.
        annotation_start = start_idx
        while annotation_start > 0 and lines[annotation_start - 1].strip().startswith("@"):
            annotation_start -= 1

        for lookahead_idx in range(start_idx, min(start_idx + 12, len(lines))):
            signature_lines.append(lines[lookahead_idx])
            signature_text = "\n".join(lines[annotation_start : lookahead_idx + 1])

            if ";" in "\n".join(signature_lines) and "{" not in "\n".join(signature_lines):
                break

            if "{" not in "\n".join(signature_lines):
                continue

            before_brace = signature_text.split("{", 1)[0]

            if not looks_like_test_method_signature(before_brace):
                break

            end_idx = find_matching_brace_end(lines, lookahead_idx)

            if end_idx is None:
                break

            # Include Javadoc only if it is directly above the actual method/annotation start.
            source_start_idx = find_javadoc_start(lines, annotation_start)

            method_text = "\n".join(lines[source_start_idx : end_idx + 1]).strip()

            # Safety cleanup: never allow extracted method to start with a stray closing brace.
            while method_text.startswith("}"):
                method_text = method_text[1:].lstrip()

            name_match = re.search(r"\bvoid\s+([A-Za-z_$][\w$]*)\s*\(", before_brace)
            method_name = name_match.group(1) if name_match else "unknown_test_method"

            methods.append(
                {
                    "method_name": method_name,
                    "source": method_text,
                }
            )

            break

    seen: set[tuple[str, str]] = set()
    unique: list[dict[str, str]] = []

    for method in methods:
        key = (method["method_name"], method["source"])
        if key not in seen:
            seen.add(key)
            unique.append(method)

    return unique


def class_name_to_file_name(test_class: str) -> str:
    return test_class.strip().split(".")[-1] + ".java"


def class_name_to_path_suffix(test_class: str) -> str:
    return test_class.strip().replace(".", "/") + ".java"


def find_test_file(checkout_dir: Path, test_class: str) -> Path | None:
    """
    Find Java file for a test class.

    Example:
        org.jfree.chart.axis.junit.AxisTests
    maps to:
        org/jfree/chart/axis/junit/AxisTests.java
    """
    expected_suffix = class_name_to_path_suffix(test_class)
    file_name = class_name_to_file_name(test_class)

    candidates = list(checkout_dir.rglob(file_name))

    for candidate in candidates:
        if candidate.as_posix().endswith(expected_suffix):
            return candidate

    return candidates[0] if candidates else None


def run_defects4j_export(property_name: str, checkout_dir: Path, defects4j_bin: str) -> list[str]:
    cmd = [
        defects4j_bin,
        "export",
        "-p",
        property_name,
        "-w",
        str(checkout_dir),
    ]

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"defects4j export failed for {property_name} in {checkout_dir}\n"
            f"STDERR:\n{result.stderr}\nSTDOUT:\n{result.stdout}"
        )

    lines: list[str] = []
    for line in result.stdout.splitlines():
        text = line.strip()
        if not text:
            continue
        if text.startswith("Running ant"):
            continue
        lines.append(text)

    return lines


def checkout_buggy_version(
    project: str,
    bug_id: str,
    checkout_dir: Path,
    defects4j_bin: str,
    force_checkout: bool,
) -> bool:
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


def select_passing_test_methods_for_bug(
    project: str,
    bug_id: str,
    checkout_dir: Path,
    defects4j_bin: str,
    passing_tests_per_bug: int,
    seed: int,
) -> dict[str, Any]:
    """
    Extract selected passing test methods for one bug.

    We use:
        candidate passing classes = tests.all - classes(tests.trigger)

    Then sample classes and extract one test method from each class.
    """
    try:
        all_test_classes = run_defects4j_export("tests.all", checkout_dir, defects4j_bin)
        trigger_tests = run_defects4j_export("tests.trigger", checkout_dir, defects4j_bin)
    except Exception as exc:
        return {
            "passing_tests": "",
            "passing_tests_found": False,
            "passing_test_classes": "",
            "passing_test_count": 0,
            "passing_tests_error": f"export_failed: {exc}",
        }

    all_test_class_set = {t.strip() for t in all_test_classes if t.strip()}
    trigger_test_set = {t.strip() for t in trigger_tests if t.strip()}
    trigger_class_set = {t.split("::", 1)[0] for t in trigger_test_set if "::" in t}

    candidate_classes = sorted(all_test_class_set - trigger_class_set)

    if not candidate_classes:
        return {
            "passing_tests": "",
            "passing_tests_found": False,
            "passing_test_classes": "",
            "passing_test_count": 0,
            "passing_tests_error": "no_candidate_passing_classes",
        }

    rng = random.Random(f"{seed}:{project}:{bug_id}")
    shuffled_classes = list(candidate_classes)
    rng.shuffle(shuffled_classes)

    selected_blocks: list[str] = []
    selected_classes: list[str] = []

    for test_class in shuffled_classes:
        if len(selected_blocks) >= passing_tests_per_bug:
            break

        test_file = find_test_file(checkout_dir, test_class)

        if test_file is None or not test_file.exists():
            continue

        source_text = test_file.read_text(encoding="utf-8", errors="replace")
        methods = extract_test_methods(source_text)

        if not methods:
            continue

        # Deterministic method selection within this class.
        method = methods[0]
        selected_classes.append(test_class)

        selected_blocks.append(
            "\n".join(
                [
                    f"Passing Test {len(selected_blocks) + 1}:",
                    f"Class: {test_class}",
                    f"Method: {method['method_name']}",
                    "Source:",
                    method["source"],
                ]
            )
        )

    if not selected_blocks:
        return {
            "passing_tests": "",
            "passing_tests_found": False,
            "passing_test_classes": json.dumps(selected_classes, ensure_ascii=False),
            "passing_test_count": 0,
            "passing_tests_error": "test_method_not_found",
        }

    return {
        "passing_tests": "\n\n---\n\n".join(selected_blocks),
        "passing_tests_found": True,
        "passing_test_classes": json.dumps(selected_classes, ensure_ascii=False),
        "passing_test_count": len(selected_blocks),
        "passing_tests_error": "",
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


def enrich_rows_with_passing_tests(
    rows: list[dict[str, str]],
    work_dir: Path,
    defects4j_bin: str,
    force_checkout: bool,
    max_bugs: int | None,
    passing_tests_per_bug: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    unique_bugs = get_unique_bugs(rows)

    if max_bugs is not None:
        unique_bugs = unique_bugs[:max_bugs]

    log_info(f"Unique bugs to process: {len(unique_bugs)}")

    passing_cache: dict[tuple[str, str], dict[str, Any]] = {}

    for project, bug_id in unique_bugs:
        key = make_join_key(project, bug_id)
        checkout_dir = work_dir / f"{project}_{bug_id}b"

        ok = checkout_buggy_version(
            project=project,
            bug_id=bug_id,
            checkout_dir=checkout_dir,
            defects4j_bin=defects4j_bin,
            force_checkout=force_checkout,
        )

        if not ok:
            passing_cache[key] = {
                "passing_tests": "",
                "passing_tests_found": False,
                "passing_test_classes": "",
                "passing_test_count": 0,
                "passing_tests_error": "checkout_failed",
            }
            continue

        passing_cache[key] = select_passing_test_methods_for_bug(
            project=project,
            bug_id=bug_id,
            checkout_dir=checkout_dir,
            defects4j_bin=defects4j_bin,
            passing_tests_per_bug=passing_tests_per_bug,
            seed=seed,
        )

        found = passing_cache[key]["passing_tests_found"]
        count = passing_cache[key]["passing_test_count"]
        log_info(f"{project}-{bug_id}: passing_tests_found={found}, count={count}")

    updated_rows: list[dict[str, Any]] = []

    for row in rows:
        updated = dict(row)
        key = make_join_key(row.get("project"), row.get("bug_id"))

        info = passing_cache.get(
            key,
            {
                "passing_tests": row.get("passing_tests", ""),
                "passing_tests_found": False,
                "passing_test_classes": "",
                "passing_test_count": 0,
                "passing_tests_error": "not_processed",
            },
        )

        updated["passing_tests"] = info["passing_tests"]
        updated["passing_tests_found"] = str(info["passing_tests_found"])
        updated["passing_test_classes"] = info["passing_test_classes"]
        updated["passing_test_count"] = str(info["passing_test_count"])
        updated["passing_tests_error"] = info["passing_tests_error"]

        updated_rows.append(updated)

    return updated_rows, passing_cache


def build_fieldnames(original_fieldnames: list[str]) -> list[str]:
    fieldnames = list(original_fieldnames)

    for col in [
        "passing_tests",
        "passing_tests_found",
        "passing_test_classes",
        "passing_test_count",
        "passing_tests_error",
    ]:
        if col not in fieldnames:
            fieldnames.append(col)

    return fieldnames


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Enrich APR-Efficiency CSV with selected passing test methods."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/apr_efficiency_enriched_with_methods.csv"),
        help="Input CSV with buggy methods.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/apr_efficiency_enriched_complete.csv"),
        help="Output complete CSV.",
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
    parser.add_argument(
        "--passing-tests-per-bug",
        type=int,
        default=3,
        help="Number of passing test methods to extract per bug.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for selecting passing test classes.",
    )
    args = parser.parse_args()

    project_root = Path.cwd().resolve()

    input_csv = args.input.resolve()
    output_csv = args.output.resolve()
    work_dir = args.work_dir.expanduser().resolve()

    log_info(f"Input CSV: {input_csv}")
    log_info(f"Output CSV: {output_csv}")
    log_info(f"Checkout work dir: {work_dir}")
    log_info(f"Passing tests per bug: {args.passing_tests_per_bug}")

    rows, original_fieldnames = read_csv_rows(input_csv)

    if not rows:
        raise ValueError("Input CSV is empty.")

    required_columns = {"patch_id", "patch", "label", "project", "bug_id"}
    missing = required_columns - set(original_fieldnames)

    if missing:
        raise ValueError(f"Input CSV missing required columns: {sorted(missing)}")

    updated_rows, passing_cache = enrich_rows_with_passing_tests(
        rows=rows,
        work_dir=work_dir,
        defects4j_bin=args.defects4j_bin,
        force_checkout=bool(args.force_checkout),
        max_bugs=args.max_bugs,
        passing_tests_per_bug=args.passing_tests_per_bug,
        seed=args.seed,
    )

    fieldnames = build_fieldnames(original_fieldnames)
    write_csv_rows(output_csv, updated_rows, fieldnames)

    total_rows = len(updated_rows)
    rows_with_passing_tests = sum(row.get("passing_tests_found") == "True" for row in updated_rows)
    rows_without_passing_tests = total_rows - rows_with_passing_tests

    unique_bugs_total = len(passing_cache)
    unique_bugs_with_passing_tests = sum(
        bool(info.get("passing_tests_found")) for info in passing_cache.values()
    )
    unique_bugs_without_passing_tests = unique_bugs_total - unique_bugs_with_passing_tests

    label_distribution: dict[str, int] = {}
    for row in updated_rows:
        label = row.get("label", "")
        label_distribution[label] = label_distribution.get(label, 0) + 1

    metadata = {
        "created_at_utc": now_utc_iso(),
        "input_csv": display_path(input_csv, project_root),
        "output_csv": display_path(output_csv, project_root),
        "work_dir": display_path(work_dir, project_root),
        "total_rows": total_rows,
        "label_distribution": label_distribution,
        "rows_with_passing_tests": rows_with_passing_tests,
        "rows_without_passing_tests": rows_without_passing_tests,
        "unique_bugs_processed": unique_bugs_total,
        "unique_bugs_with_passing_tests": unique_bugs_with_passing_tests,
        "unique_bugs_without_passing_tests": unique_bugs_without_passing_tests,
        "passing_tests_per_bug": args.passing_tests_per_bug,
        "seed": args.seed,
        "max_bugs": args.max_bugs,
        "columns": fieldnames,
        "notes": {
            "passing_tests": (
                "Selected by exporting all Defects4J test classes, excluding triggering "
                "test classes, sampling candidate passing classes, and extracting one "
                "test method from each selected class."
            ),
            "strictness": (
                "These are candidate passing tests/classes; individual test execution is "
                "not performed by this script."
            ),
        },
    }

    metadata_path = output_csv.with_suffix(".metadata.json")
    write_json(metadata_path, metadata)

    print("\n=== APR-Efficiency Passing Test Enrichment Complete ===")
    print(f"Output CSV: {output_csv}")
    print(f"Metadata: {metadata_path}")
    print(f"Total rows: {total_rows}")
    print(f"Rows with passing_tests: {rows_with_passing_tests}")
    print(f"Rows without passing_tests: {rows_without_passing_tests}")
    print(f"Unique bugs with passing_tests: {unique_bugs_with_passing_tests}/{unique_bugs_total}")


if __name__ == "__main__":
    main()