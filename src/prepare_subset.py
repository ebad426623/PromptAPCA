from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from utils import ensure_dir, load_dataset, log_info, now_utc_iso, resolve_path, write_json


def display_path(path: Path, base_dir: Path | None = None) -> str:
    """
    Store clean paths in metadata.

    If possible, store project-relative paths instead of absolute local paths.
    """
    try:
        if base_dir is not None:
            return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        pass

    return path.name


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare stratified APCA subset.")
    parser.add_argument("--input", required=True, help="Path to raw CSV dataset.")
    parser.add_argument(
        "--output",
        default="data/processed/subset_200_balanced.csv",
        help="Path to output subset CSV.",
    )
    parser.add_argument("--n-correct", type=int, default=100, help="Rows with label=correct.")
    parser.add_argument(
        "--n-overfitting",
        type=int,
        default=100,
        help="Rows with label=overfitting.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--require-buggy-method",
        action="store_true",
        help="Only sample rows where buggy_method_found is True.",
    )
    parser.add_argument(
        "--require-passing-tests",
        action="store_true",
        help="Only sample rows where passing_tests_found is True.",
    )
    return parser


def _as_bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def filter_dataset(
    df: pd.DataFrame,
    require_buggy_method: bool,
    require_passing_tests: bool,
) -> pd.DataFrame:
    filtered = df.copy()

    if require_buggy_method:
        if "buggy_method_found" not in filtered.columns:
            raise ValueError(
                "--require-buggy-method was used, but dataset has no 'buggy_method_found' column."
            )

        before = len(filtered)
        filtered = filtered[_as_bool_series(filtered["buggy_method_found"])].copy()
        log_info(f"Filtered rows requiring buggy_method: {before} → {len(filtered)}")

    if require_passing_tests:
        if "passing_tests_found" not in filtered.columns:
            raise ValueError(
                "--require-passing-tests was used, but dataset has no 'passing_tests_found' column."
            )

        before = len(filtered)
        filtered = filtered[_as_bool_series(filtered["passing_tests_found"])].copy()
        log_info(f"Filtered rows requiring passing_tests: {before} → {len(filtered)}")

    if filtered.empty:
        raise ValueError("No rows remain after filtering.")

    return filtered.reset_index(drop=True)


def stratified_subset(
    df: pd.DataFrame,
    n_correct: int,
    n_overfitting: int,
    seed: int,
) -> pd.DataFrame:
    correct_df = df[df["label"] == "correct"]
    overfit_df = df[df["label"] == "overfitting"]

    if len(correct_df) < n_correct:
        raise ValueError(f"Not enough correct rows: requested {n_correct}, found {len(correct_df)}")
    if len(overfit_df) < n_overfitting:
        raise ValueError(
            f"Not enough overfitting rows: requested {n_overfitting}, found {len(overfit_df)}"
        )

    sampled = pd.concat(
        [
            correct_df.sample(n=n_correct, random_state=seed),
            overfit_df.sample(n=n_overfitting, random_state=seed),
        ],
        ignore_index=True,
    ).sample(frac=1.0, random_state=seed)

    return sampled.reset_index(drop=True)


def main() -> None:
    args = build_parser().parse_args()
    root = Path(".").resolve()
    input_path = resolve_path(args.input, root)
    output_path = resolve_path(args.output, root)
    log_info(f"Preparing subset from: {input_path}")

    if not input_path.exists():
        candidates = sorted(
            [str(p) for p in (root / "data").glob("**/*.csv") if "cs539" not in str(p).lower()]
        )
        hint = "\n".join(candidates[:10]) if candidates else "No CSV files found under data/."
        raise FileNotFoundError(
            f"Input CSV not found: {input_path}\n"
            "Use a real dataset path.\n"
            f"Available CSV candidates:\n{hint}"
        )

    df = load_dataset(input_path)
    original_rows = int(len(df))

    df = filter_dataset(
        df=df,
        require_buggy_method=bool(args.require_buggy_method),
        require_passing_tests=bool(args.require_passing_tests),
    )

    label_counts_before_sampling = df["label"].value_counts().to_dict()
    log_info(f"Available rows before sampling: {len(df)}")
    log_info(f"Available label distribution: {label_counts_before_sampling}")

    subset_df = stratified_subset(
        df=df,
        n_correct=args.n_correct,
        n_overfitting=args.n_overfitting,
        seed=args.seed,
    )

    log_info(
        f"Sampled rows: total={len(subset_df)} "
        f"correct={args.n_correct} overfitting={args.n_overfitting}"
    )

    ensure_dir(output_path.parent)
    subset_df.to_csv(output_path, index=False)

    metadata = {
        "created_at_utc": now_utc_iso(),
        "source_dataset": display_path(input_path, root),
        "subset_path": display_path(output_path, root),
        "seed": args.seed,
        "require_buggy_method": bool(args.require_buggy_method),
        "require_passing_tests": bool(args.require_passing_tests),
        "source_rows_before_filtering": original_rows,
        "source_rows_after_filtering": int(len(df)),
        "available_label_distribution_after_filtering": {
            str(k): int(v) for k, v in label_counts_before_sampling.items()
        },
        "counts": {
            "total": int(len(subset_df)),
            "correct": int((subset_df["label"] == "correct").sum()),
            "overfitting": int((subset_df["label"] == "overfitting").sum()),
        },
        "columns": subset_df.columns.tolist(),
    }

    metadata_path = output_path.with_suffix(".metadata.json")
    write_json(metadata_path, metadata)

    print(f"Saved subset CSV: {output_path}")
    print(f"Saved subset metadata: {metadata_path}")


if __name__ == "__main__":
    main()