"""
Prepare APR-Efficiency dataset for APCA experiments.

Walks the APR-Efficiency repo structure, extracts patches from PFL (Perfect Fault Localization),
parses labels from folder names, and outputs a CSV with columns:
patch_id, patch, label, project, bug_id, apr_tool, fl_condition

Usage:
    python prepare_apr_efficiency.py --apr-efficiency-root ../APR-Efficiency --output data/apr_efficiency_raw.csv
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
from typing import Any

import pandas as pd

from utils import ensure_dir, log_info, normalize_label, write_json


def parse_patch_folder_name(folder_name: str) -> dict[str, str] | None:
    """
    Parse folder name like 'Chart-14_C' or 'Math-28_P' into components.

    Returns dict with keys: project, bug_id, label_suffix
    Returns None if parsing fails.
    """
    match = re.match(r"^([A-Za-z]+)-(\d+)_([CP])$", folder_name)
    if not match:
        return None
    project, bug_id, label_suffix = match.groups()
    return {
        "project": project,
        "bug_id": bug_id,
        "label_suffix": label_suffix,
    }


def label_from_suffix(suffix: str) -> str:
    """Convert _C or _P suffix to correct/overfitting."""
    return "correct" if suffix == "C" else "overfitting"


def compute_patch_hash(patch_text: str) -> str:
    """Compute SHA256 hash of patch content for deduplication."""
    return hashlib.sha256(patch_text.encode("utf-8")).hexdigest()[:16]


def extract_patches_from_pfl(
    apr_efficiency_root: Path,
    fl_condition: str = "PFL",
) -> list[dict[str, Any]]:
    """
    Walk Patches/PFL/ and extract all valid patches.

    Returns list of dicts with keys:
        patch_id, patch, label, project, bug_id, apr_tool, fl_condition, source_path, patch_hash
    """
    patches_dir = apr_efficiency_root / "Patches" / fl_condition
    if not patches_dir.exists():
        raise FileNotFoundError(f"Patches directory not found: {patches_dir}")

    rows: list[dict[str, Any]] = []
    skipped_empty = 0
    skipped_multi = 0

    for tool_dir in sorted([d for d in patches_dir.iterdir() if d.is_dir()]):
        apr_tool = tool_dir.name

        for bug_folder in sorted([d for d in tool_dir.iterdir() if d.is_dir()]):
            parsed = parse_patch_folder_name(bug_folder.name)
            if parsed is None:
                log_info(f"Skipping unparseable folder: {bug_folder.name}")
                continue

            project = parsed["project"]
            bug_id = parsed["bug_id"]
            label = label_from_suffix(parsed["label_suffix"])

            # Find .txt patch files
            patch_files = sorted(bug_folder.glob("*.txt"))
            if len(patch_files) == 0:
                skipped_empty += 1
                continue
            if len(patch_files) > 1:
                skipped_multi += 1
                continue

            patch_file = patch_files[0]
            patch_text = patch_file.read_text(encoding="utf-8", errors="replace")
            patch_hash = compute_patch_hash(patch_text)

            patch_id = f"{apr_tool}_{project}_{bug_id}_{parsed['label_suffix']}_{fl_condition}"

            rows.append(
                {
                    "patch_id": patch_id,
                    "patch": patch_text,
                    "label": label,
                    "project": project,
                    "bug_id": bug_id,
                    "apr_tool": apr_tool,
                    "fl_condition": fl_condition,
                    "source_path": str(bug_folder.relative_to(apr_efficiency_root)),
                    "patch_hash": patch_hash,
                }
            )

    log_info(f"Extracted {len(rows)} patches from {fl_condition}")
    log_info(f"Skipped {skipped_empty} empty folders, {skipped_multi} multi-file folders")
    return rows


def deduplicate_patches(patches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Remove duplicate patches based on patch_hash.

    Keeps the first occurrence of each unique patch.
    """
    seen_hashes: set[str] = set()
    unique_patches: list[dict[str, Any]] = []

    for patch in patches:
        patch_hash = patch["patch_hash"]
        if patch_hash not in seen_hashes:
            seen_hashes.add(patch_hash)
            unique_patches.append(patch)

    removed = len(patches) - len(unique_patches)
    log_info(f"Deduplication: {len(patches)} → {len(unique_patches)} ({removed} duplicates removed)")
    return unique_patches


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare APR-Efficiency dataset.")
    parser.add_argument(
        "--apr-efficiency-root",
        type=Path,
        required=True,
        help="Path to cloned APR-Efficiency repo root.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/apr_efficiency_raw.csv"),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--fl-condition",
        default="PFL",
        choices=["PFL", "NFL"],
        help="Fault localization condition (default: PFL).",
    )
    args = parser.parse_args()

    apr_efficiency_root = args.apr_efficiency_root.resolve()
    output_path = args.output.resolve()

    log_info(f"APR-Efficiency root: {apr_efficiency_root}")
    log_info(f"Output CSV: {output_path}")

    patches = extract_patches_from_pfl(apr_efficiency_root, fl_condition=args.fl_condition)
    patches = deduplicate_patches(patches)

    df = pd.DataFrame(patches)
    df["label"] = df["label"].apply(normalize_label)

    label_counts = df["label"].value_counts().to_dict()
    log_info(f"Label distribution: {label_counts}")

    ensure_dir(output_path.parent)
    df.to_csv(output_path, index=False)

    metadata = {
        "source_repo": "TruX-DTF/APR-Efficiency",
        "fl_condition": args.fl_condition,
        "total_patches": int(len(df)),
        "label_distribution": {k: int(v) for k, v in label_counts.items()},
        "columns": df.columns.tolist(),
    }
    metadata_path = output_path.with_suffix(".metadata.json")
    write_json(metadata_path, metadata)

    print(f"\n=== APR-Efficiency Dataset Prepared ===")
    print(f"Output CSV: {output_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Total patches: {len(df)}")
    print(f"Label distribution: {label_counts}")


if __name__ == "__main__":
    main()