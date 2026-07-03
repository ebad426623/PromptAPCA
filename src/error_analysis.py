from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run APCA error analysis.")
    parser.add_argument(
        "--rq1-results",
        required=True,
        help="Path to RQ1 master_results.csv.",
    )
    parser.add_argument(
        "--rq2-results",
        required=True,
        help="Path to RQ2 master_results.csv.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/error_analysis",
        help="Directory to save error analysis CSV files.",
    )
    return parser


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def normalize_bool(value) -> bool:
    return str(value).strip().lower() == "true"


def save_rq1_patch_only_vs_patch_buggy_method(rq1_df: pd.DataFrame, output_dir: Path) -> None:
    rq1 = rq1_df.copy()
    rq1["match_bool"] = rq1["match"].apply(normalize_bool)

    patch_only = rq1[
        (rq1["content_config"] == "patch_only")
        & (rq1["strategy_config"] == "zero_shot")
    ][["patch_id", "ground_truth", "parsed_label", "match_bool", "raw_response", "reasoning", "prompt"]]

    patch_buggy = rq1[
        (rq1["content_config"] == "patch_buggy_method")
        & (rq1["strategy_config"] == "zero_shot")
    ][["patch_id", "parsed_label", "match_bool", "raw_response", "reasoning", "prompt"]]

    merged = patch_only.merge(
        patch_buggy,
        on="patch_id",
        suffixes=("_patch_only", "_patch_buggy_method"),
    )

    helped = merged[
        (merged["match_bool_patch_only"] == False)
        & (merged["match_bool_patch_buggy_method"] == True)
    ].copy()

    hurt = merged[
        (merged["match_bool_patch_only"] == True)
        & (merged["match_bool_patch_buggy_method"] == False)
    ].copy()

    both_wrong = merged[
        (merged["match_bool_patch_only"] == False)
        & (merged["match_bool_patch_buggy_method"] == False)
    ].copy()

    both_correct = merged[
        (merged["match_bool_patch_only"] == True)
        & (merged["match_bool_patch_buggy_method"] == True)
    ].copy()

    helped.to_csv(output_dir / "rq1_buggy_method_helped.csv", index=False)
    hurt.to_csv(output_dir / "rq1_buggy_method_hurt.csv", index=False)
    both_wrong.to_csv(output_dir / "rq1_both_patch_only_and_patch_buggy_method_wrong.csv", index=False)
    both_correct.to_csv(output_dir / "rq1_both_patch_only_and_patch_buggy_method_correct.csv", index=False)

    summary = pd.DataFrame(
        [
            {"category": "buggy_method_helped", "count": len(helped)},
            {"category": "buggy_method_hurt", "count": len(hurt)},
            {"category": "both_wrong", "count": len(both_wrong)},
            {"category": "both_correct", "count": len(both_correct)},
        ]
    )

    summary.to_csv(output_dir / "rq1_patch_only_vs_patch_buggy_method_summary.csv", index=False)

    print("\n=== RQ1 Error Analysis: patch_only vs patch_buggy_method ===")
    print(summary.to_string(index=False))


def save_rq2_strategy_comparison(rq2_df: pd.DataFrame, output_dir: Path) -> None:
    rq2 = rq2_df.copy()
    rq2["match_bool"] = rq2["match"].apply(normalize_bool)

    base_cols = [
        "patch_id",
        "ground_truth",
        "strategy_config",
        "parsed_label",
        "match_bool",
        "raw_response",
        "reasoning",
        "prompt",
    ]

    rq2 = rq2[
        (rq2["content_config"] == "patch_buggy_method")
        & (rq2["strategy_config"].isin(["zero_shot", "few_shot", "cot"]))
    ][base_cols].copy()

    zero = rq2[rq2["strategy_config"] == "zero_shot"].rename(
        columns={
            "parsed_label": "pred_zero_shot",
            "match_bool": "match_zero_shot",
            "raw_response": "raw_zero_shot",
            "reasoning": "reasoning_zero_shot",
            "prompt": "prompt_zero_shot",
        }
    ).drop(columns=["strategy_config"])

    few = rq2[rq2["strategy_config"] == "few_shot"].rename(
        columns={
            "parsed_label": "pred_few_shot",
            "match_bool": "match_few_shot",
            "raw_response": "raw_few_shot",
            "reasoning": "reasoning_few_shot",
            "prompt": "prompt_few_shot",
        }
    ).drop(columns=["strategy_config", "ground_truth"])

    cot = rq2[rq2["strategy_config"] == "cot"].rename(
        columns={
            "parsed_label": "pred_cot",
            "match_bool": "match_cot",
            "raw_response": "raw_cot",
            "reasoning": "reasoning_cot",
            "prompt": "prompt_cot",
        }
    ).drop(columns=["strategy_config", "ground_truth"])

    merged = zero.merge(few, on="patch_id").merge(cot, on="patch_id")

    zero_only_correct = merged[
        (merged["match_zero_shot"] == True)
        & (merged["match_few_shot"] == False)
        & (merged["match_cot"] == False)
    ].copy()

    zero_and_cot_correct_few_wrong = merged[
        (merged["match_zero_shot"] == True)
        & (merged["match_cot"] == True)
        & (merged["match_few_shot"] == False)
    ].copy()

    few_shot_hurt = merged[
        (merged["match_zero_shot"] == True)
        & (merged["match_few_shot"] == False)
    ].copy()

    cot_hurt = merged[
        (merged["match_zero_shot"] == True)
        & (merged["match_cot"] == False)
    ].copy()

    all_wrong = merged[
        (merged["match_zero_shot"] == False)
        & (merged["match_few_shot"] == False)
        & (merged["match_cot"] == False)
    ].copy()

    all_correct = merged[
        (merged["match_zero_shot"] == True)
        & (merged["match_few_shot"] == True)
        & (merged["match_cot"] == True)
    ].copy()

    zero_only_correct.to_csv(output_dir / "rq2_zero_only_correct.csv", index=False)
    zero_and_cot_correct_few_wrong.to_csv(output_dir / "rq2_zero_and_cot_correct_few_wrong.csv", index=False)
    few_shot_hurt.to_csv(output_dir / "rq2_few_shot_hurt_vs_zero_shot.csv", index=False)
    cot_hurt.to_csv(output_dir / "rq2_cot_hurt_vs_zero_shot.csv", index=False)
    all_wrong.to_csv(output_dir / "rq2_all_strategies_wrong.csv", index=False)
    all_correct.to_csv(output_dir / "rq2_all_strategies_correct.csv", index=False)

    summary = pd.DataFrame(
        [
            {"category": "zero_only_correct", "count": len(zero_only_correct)},
            {"category": "zero_and_cot_correct_few_wrong", "count": len(zero_and_cot_correct_few_wrong)},
            {"category": "few_shot_hurt_vs_zero_shot", "count": len(few_shot_hurt)},
            {"category": "cot_hurt_vs_zero_shot", "count": len(cot_hurt)},
            {"category": "all_strategies_wrong", "count": len(all_wrong)},
            {"category": "all_strategies_correct", "count": len(all_correct)},
        ]
    )

    summary.to_csv(output_dir / "rq2_strategy_comparison_summary.csv", index=False)

    print("\n=== RQ2 Error Analysis: zero_shot vs few_shot vs cot ===")
    print(summary.to_string(index=False))


def save_confusion_tables(df: pd.DataFrame, output_dir: Path, prefix: str) -> None:
    rows = []

    for (content_config, strategy_config), group in df.groupby(["content_config", "strategy_config"]):
        table = pd.crosstab(
            group["ground_truth"],
            group["parsed_label"],
            rownames=["ground_truth"],
            colnames=["prediction"],
        )

        for gt in ["correct", "overfitting"]:
            for pred in ["correct", "overfitting", "unknown"]:
                rows.append(
                    {
                        "content_config": content_config,
                        "strategy_config": strategy_config,
                        "ground_truth": gt,
                        "prediction": pred,
                        "count": int(table.loc[gt, pred]) if gt in table.index and pred in table.columns else 0,
                    }
                )

    out = pd.DataFrame(rows)
    out.to_csv(output_dir / f"{prefix}_confusion_counts.csv", index=False)


def main() -> None:
    args = build_parser().parse_args()

    rq1_path = Path(args.rq1_results)
    rq2_path = Path(args.rq2_results)
    output_dir = Path(args.output_dir)

    ensure_dir(output_dir)

    rq1_df = pd.read_csv(rq1_path)
    rq2_df = pd.read_csv(rq2_path)

    save_rq1_patch_only_vs_patch_buggy_method(rq1_df, output_dir)
    save_rq2_strategy_comparison(rq2_df, output_dir)
    save_confusion_tables(rq1_df, output_dir, prefix="rq1")
    save_confusion_tables(rq2_df, output_dir, prefix="rq2")

    print("\nSaved error analysis to:", output_dir)


if __name__ == "__main__":
    main()