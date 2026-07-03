from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from utils import ensure_dir, write_jsonl


def build_analysis_artifacts(
    results_df: pd.DataFrame,
    analysis_dir: Path,
    slowest_n: int = 25,
) -> dict[str, Any]:
    ensure_dir(analysis_dir)

    misclassified_df = results_df[
        (results_df["parsed_label"] != "unknown")
        & (results_df["parsed_label"] != results_df["ground_truth"])
    ].copy()
    parse_failures_df = results_df[~results_df["parse_success"]].copy()
    slowest_df = results_df.sort_values("latency_seconds", ascending=False).head(slowest_n).copy()

    artifacts = [
        ("misclassified_cases", misclassified_df),
        ("parse_failures", parse_failures_df),
        ("slowest_samples", slowest_df),
    ]
    for stem, df in artifacts:
        csv_path = analysis_dir / f"{stem}.csv"
        jsonl_path = analysis_dir / f"{stem}.jsonl"
        df.to_csv(csv_path, index=False)
        write_jsonl(jsonl_path, df.to_dict(orient="records"))

    return {
        "misclassified_count": int(len(misclassified_df)),
        "parse_failure_count": int(len(parse_failures_df)),
        "slowest_saved": int(len(slowest_df)),
    }
