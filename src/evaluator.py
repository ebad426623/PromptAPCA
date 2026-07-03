from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


VALID_LABELS = {"correct", "overfitting"}


def compute_metrics(predictions_df: pd.DataFrame) -> dict[str, Any]:
    if predictions_df.empty:
        return {
            "total_samples": 0,
            "valid_predictions": 0,
            "unknown_predictions": 0,
            "coverage": 0.0,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
        }

    valid_df = predictions_df[predictions_df["parsed_label"].isin(VALID_LABELS)].copy()
    total = int(len(predictions_df))
    valid = int(len(valid_df))
    unknown = int(total - valid)
    coverage = valid / total if total else 0.0

    if valid == 0:
        return {
            "total_samples": total,
            "valid_predictions": valid,
            "unknown_predictions": unknown,
            "coverage": coverage,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
        }

    y_true = valid_df["ground_truth"]
    y_pred = valid_df["parsed_label"]
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        pos_label="correct",
        zero_division=0,
    )
    return {
        "total_samples": total,
        "valid_predictions": valid,
        "unknown_predictions": unknown,
        "coverage": coverage,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def metrics_by_condition(predictions_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    grouped = predictions_df.groupby(["content_config", "strategy_config"], dropna=False)
    for (content_config, strategy_config), group in grouped:
        summary = compute_metrics(group)
        summary.update(
            {
                "content_config": content_config,
                "strategy_config": strategy_config,
                "parse_success_rate": float(group["parse_success"].mean()),
                "avg_latency_seconds": float(group["latency_seconds"].mean()),
                "model_success_rate": float(group["model_success"].mean()),
            }
        )
        rows.append(summary)
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(["strategy_config", "content_config"]).reset_index(drop=True)
    return result
