from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd
from tqdm import tqdm

from analysis import build_analysis_artifacts
from evaluator import compute_metrics, metrics_by_condition
from llm_runner import run_model
from parser import parse_model_response
from prompt_builder import build_prompt
from utils import (
    ensure_base_dirs,
    ensure_dir,
    load_dataset,
    log_info,
    now_utc_iso,
    read_json,
    resolve_path,
    sanitize_filename,
    set_random_seed,
    summarize_missing_context,
    validate_dataset_for_content,
    write_json,
    write_jsonl,
)


RQ1_CONTENT_ORDER = [
    "patch_only",
    "failing_test_only",
    "buggy_method_only",
    "passing_tests_only",
    "patch_failing_test",
    "patch_buggy_method",
    "patch_passing_tests",
    "failing_test_buggy_method",
    "failing_test_passing_tests",
    "buggy_method_passing_tests",
    "patch_failing_test_buggy_method",
    "patch_failing_test_passing_tests",
    "patch_buggy_method_passing_tests",
    "patch_failing_test_buggy_method_passing_tests",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run APCA prompt experiments.")
    parser.add_argument(
        "--config",
        default="configs/experiment_config.json",
        help="Path to experiment config JSON.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional limit for fast debug runs.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run pipeline without calling Ollama for smoke tests.",
    )
    return parser.parse_args()


def _resolve_project_root(config: dict[str, Any], config_dir: Path) -> Path:
    project_root_value = Path(config.get("project_root", "."))

    if project_root_value.is_absolute():
        return project_root_value.resolve()

    cwd_candidate = Path.cwd() / project_root_value
    config_candidate = config_dir / project_root_value

    if cwd_candidate.exists():
        return cwd_candidate.resolve()

    return config_candidate.resolve()


def _mock_response(row: dict[str, Any]) -> str:
    label = str(row.get("label", "overfitting")).upper()
    return json.dumps(
        {
            "label": label,
            "reasoning": "Mock response for pipeline testing.",
        },
        ensure_ascii=False,
    )


def _ordered_condition_metrics(
    condition_metrics_df: pd.DataFrame,
    content_configs: list[str],
    strategy_configs: list[str],
) -> pd.DataFrame:
    """
    Keep the metrics table in the experiment/config order instead of alphabetical order.
    """
    content_order = {name: idx for idx, name in enumerate(content_configs)}
    strategy_order = {name: idx for idx, name in enumerate(strategy_configs)}

    ordered = condition_metrics_df.copy()
    ordered["_content_order"] = ordered["content_config"].map(content_order)
    ordered["_strategy_order"] = ordered["strategy_config"].map(strategy_order)

    ordered = ordered.sort_values(
        by=["_content_order", "_strategy_order"],
        kind="stable",
    ).drop(columns=["_content_order", "_strategy_order"])

    return ordered.reset_index(drop=True)


def _sample_balanced_few_shot_examples(
    few_shot_pool: pd.DataFrame,
    fallback_pool: pd.DataFrame,
    target_patch_id: Any,
    rng: random.Random,
    per_label: int,
) -> list[dict[str, Any]]:
    if per_label <= 0:
        raise ValueError("few_shot_examples_per_label must be >= 1.")

    target_id = str(target_patch_id or "").strip()

    pool = few_shot_pool.copy()
    fallback = fallback_pool.copy()

    if target_id:
        if "patch_id" in pool.columns:
            pool = pool[pool["patch_id"].astype(str) != target_id]
        if "patch_id" in fallback.columns:
            fallback = fallback[fallback["patch_id"].astype(str) != target_id]

    examples: list[dict[str, Any]] = []

    for label in ("correct", "overfitting"):
        label_pool = pool[pool["label"] == label]

        if len(label_pool) < per_label:
            needed = per_label - len(label_pool)
            fallback_label_pool = fallback[fallback["label"] == label]

            if not label_pool.empty and "patch_id" in fallback_label_pool.columns:
                existing_ids = set(label_pool["patch_id"].astype(str).tolist())
                fallback_label_pool = fallback_label_pool[
                    ~fallback_label_pool["patch_id"].astype(str).isin(existing_ids)
                ]

            if needed > 0 and not fallback_label_pool.empty:
                extra_seed = rng.randint(0, 10_000_000)
                extra_rows = fallback_label_pool.sample(
                    n=min(needed, len(fallback_label_pool)),
                    random_state=extra_seed,
                )
                label_pool = pd.concat([label_pool, extra_rows], ignore_index=True)

        if label_pool.empty:
            raise ValueError(f"No available few-shot rows with label='{label}' after filtering.")

        sample_n = min(per_label, len(label_pool))
        sample_seed = rng.randint(0, 10_000_000)
        sampled = label_pool.sample(n=sample_n, random_state=sample_seed)

        examples.extend(sampled.to_dict(orient="records"))

    rng.shuffle(examples)
    return examples


def _load_few_shot_pool_if_needed(
    config: dict[str, Any],
    root: Path,
    strategy_configs: list[str],
) -> pd.DataFrame:
    if "few_shot" not in strategy_configs:
        return pd.DataFrame()

    few_shot_path = config.get("few_shot_examples_path")

    if not few_shot_path:
        raise ValueError("few_shot is selected but few_shot_examples_path is missing in config.")

    few_shot_pool = load_dataset(resolve_path(few_shot_path, root))
    label_counts = few_shot_pool["label"].value_counts().to_dict()

    log_info(f"Loaded few-shot pool: {len(few_shot_pool)} rows")
    log_info(f"Few-shot pool label distribution: {label_counts}")

    return few_shot_pool


def _get_content_configs(config: dict[str, Any]) -> list[str]:
    """
    Use the config order if provided. Otherwise use the canonical RQ1 order.
    """
    configs = list(config.get("selected_content_configs") or RQ1_CONTENT_ORDER)

    unknown = [name for name in configs if name not in RQ1_CONTENT_ORDER]
    if unknown:
        log_info(f"Warning: content configs not in canonical RQ1 order list: {unknown}")

    return configs


def _format_runtime(seconds: float) -> str:
    total_seconds = int(round(seconds))
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60

    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"

    if minutes > 0:
        return f"{minutes}m {secs}s"

    return f"{secs}s"


def run_experiment(
    config: dict[str, Any],
    max_samples: int | None,
    mock_mode: bool,
    config_dir: Path,
) -> None:
    run_start_time = perf_counter()

    root = _resolve_project_root(config=config, config_dir=config_dir)
    ensure_base_dirs(root)

    output_dir = ensure_dir((root / Path(config["output_dir"])).resolve())

    run_id = f'{config.get("run_name_prefix", "run")}_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    run_dir = ensure_dir(output_dir / run_id)

    response_dir = ensure_dir(run_dir / "responses")
    analysis_dir = ensure_dir(run_dir / "analysis")
    condition_metrics_dir = ensure_dir(run_dir / "condition_metrics_per_config")

    write_json(run_dir / "effective_config.json", config)

    log_info(f"Run started: {run_id}")
    log_info(f"Run directory: {run_dir}")

    set_random_seed(int(config["random_seed"]))

    dataset_path = resolve_path(config["dataset_path"], root)
    dataset = load_dataset(dataset_path)

    if max_samples is not None:
        dataset = dataset.head(max_samples).copy()

    log_info(f"Loaded dataset rows: {len(dataset)}")

    content_configs = _get_content_configs(config)
    strategy_configs = list(config["selected_strategy_configs"])

    total_expected_predictions = len(dataset) * len(content_configs) * len(strategy_configs)
    log_info(
        "Planned predictions: "
        f"{len(dataset)} samples × {len(content_configs)} content configs × "
        f"{len(strategy_configs)} strategies = {total_expected_predictions}"
    )

    few_shot_pool = _load_few_shot_pool_if_needed(
        config=config,
        root=root,
        strategy_configs=strategy_configs,
    )

    few_shot_examples_per_label = int(config.get("few_shot_examples_per_label", 1))
    few_shot_sampling_mode = str(config.get("few_shot_sampling_mode", "per_target")).strip().lower()

    if few_shot_sampling_mode not in {"per_target", "per_run"}:
        raise ValueError("few_shot_sampling_mode must be 'per_target' or 'per_run'.")

    few_shot_rng = random.Random(int(config["random_seed"]))
    per_run_few_shot_cache: dict[str, list[dict[str, Any]]] = {}

    all_records: list[dict[str, Any]] = []

    for content_config in content_configs:
        validate_dataset_for_content(dataset, content_config)

        missing_summary = summarize_missing_context(
            dataset,
            columns=set(dataset.columns).intersection(
                {
                    "patch",
                    "failing_test",
                    "error_message",
                    "buggy_method",
                    "passing_tests",
                }
            ),
        )

        log_info(f"Content={content_config} | missing field counts: {missing_summary}")

        for strategy_config in strategy_configs:
            if strategy_config == "few_shot" and few_shot_pool.empty:
                raise ValueError(
                    "few_shot strategy is selected but few_shot_examples_path is missing or empty."
                )

            condition_start_time = perf_counter()

            log_info(f"Running condition: content={content_config}, strategy={strategy_config}")

            desc = f"{content_config} | {strategy_config}"

            for _, row in tqdm(
                dataset.iterrows(),
                total=len(dataset),
                desc=desc,
            ):
                row_dict = row.to_dict()

                few_shot_examples_for_row: list[dict[str, Any]] | None = None

                if strategy_config == "few_shot":
                    patch_id = row_dict.get("patch_id")

                    if few_shot_sampling_mode == "per_target":
                        few_shot_examples_for_row = _sample_balanced_few_shot_examples(
                            few_shot_pool=few_shot_pool,
                            fallback_pool=dataset,
                            target_patch_id=patch_id,
                            rng=few_shot_rng,
                            per_label=few_shot_examples_per_label,
                        )
                    else:
                        cache_key = str(patch_id or "")

                        if cache_key not in per_run_few_shot_cache:
                            per_run_few_shot_cache[cache_key] = _sample_balanced_few_shot_examples(
                                few_shot_pool=few_shot_pool,
                                fallback_pool=dataset,
                                target_patch_id=patch_id,
                                rng=few_shot_rng,
                                per_label=few_shot_examples_per_label,
                            )

                        few_shot_examples_for_row = per_run_few_shot_cache[cache_key]

                prompt = build_prompt(
                    row=row_dict,
                    content_config=content_config,
                    strategy_config=strategy_config,
                    few_shot_examples=few_shot_examples_for_row,
                )

                if mock_mode:
                    raw_text = _mock_response(row_dict)
                    latency_seconds = 0.0
                    model_success = True
                    model_error = None
                    attempt_count = 0
                    model_meta: dict[str, Any] = {"mock_mode": True}
                else:
                    llm_result = run_model(
                        prompt=prompt,
                        model_name=config["model_name"],
                        temperature=float(config.get("temperature", 0.0)),
                        num_predict=config.get("num_predict"),
                        max_retries=int(config.get("max_retries", 2)),
                        retry_delay_seconds=float(config.get("retry_delay_seconds", 1.0)),
                    )

                    raw_text = llm_result.raw_text
                    latency_seconds = llm_result.latency_seconds
                    model_success = llm_result.success
                    model_error = llm_result.error
                    attempt_count = llm_result.attempt_count
                    model_meta = llm_result.response_metadata

                parse_result = parse_model_response(raw_text)

                gt = str(row_dict["label"]).lower()
                pred = parse_result.parsed_label
                patch_id = row_dict.get("patch_id")

                record = {
                    "patch_id": patch_id,
                    "ground_truth": gt,
                    "content_config": content_config,
                    "strategy_config": strategy_config,
                    "model_name": config["model_name"],
                    "raw_response": raw_text,
                    "parsed_label": pred,
                    "reasoning": parse_result.reasoning,
                    "parse_success": parse_result.parse_success,
                    "parse_mode": parse_result.parse_mode,
                    "latency_seconds": latency_seconds,
                    "match": gt == pred,
                    "timestamp": now_utc_iso(),
                    "prompt": prompt,
                    "model_success": model_success,
                    "model_error": model_error,
                    "attempt_count": attempt_count,
                    "llm_metadata": json.dumps(model_meta, ensure_ascii=False),
                }

                all_records.append(record)

                safe_patch_id = sanitize_filename(patch_id)
                response_file = response_dir / f"{content_config}__{strategy_config}__{safe_patch_id}.json"
                write_json(response_file, record)

            condition_df = pd.DataFrame(
                [
                    r
                    for r in all_records
                    if r["content_config"] == content_config
                    and r["strategy_config"] == strategy_config
                ]
            )

            condition_metrics = compute_metrics(condition_df)

            condition_runtime_seconds = perf_counter() - condition_start_time

            condition_metrics.update(
                {
                    "content_config": content_config,
                    "strategy_config": strategy_config,
                    "parse_success_rate": float(condition_df["parse_success"].mean()),
                    "avg_latency_seconds": float(condition_df["latency_seconds"].mean()),
                    "condition_runtime_seconds": round(condition_runtime_seconds, 3),
                    "condition_runtime_minutes": round(condition_runtime_seconds / 60, 3),
                }
            )

            write_json(
                condition_metrics_dir / f"{content_config}__{strategy_config}.json",
                condition_metrics,
            )

            log_info(
                f"Completed condition: {content_config} + {strategy_config} | "
                f"accuracy={condition_metrics.get('accuracy')} "
                f"f1={condition_metrics.get('f1')} | "
                f"runtime={_format_runtime(condition_runtime_seconds)}"
            )

    results_df = pd.DataFrame(all_records)

    if results_df.empty:
        raise RuntimeError("No records were generated. Check dataset and configuration.")

    master_csv = run_dir / "master_results.csv"
    master_jsonl = run_dir / "master_results.jsonl"

    results_df.to_csv(master_csv, index=False)
    write_jsonl(master_jsonl, results_df.to_dict(orient="records"))

    condition_metrics_df = metrics_by_condition(results_df)
    condition_metrics_df = _ordered_condition_metrics(
        condition_metrics_df=condition_metrics_df,
        content_configs=content_configs,
        strategy_configs=strategy_configs,
    )

    # Add runtime columns to final condition_metrics.csv from per-config JSON files.
    runtime_rows: dict[tuple[str, str], dict[str, float]] = {}
    for metrics_path in condition_metrics_dir.glob("*.json"):
        payload = read_json(metrics_path)
        key = (str(payload["content_config"]), str(payload["strategy_config"]))
        runtime_rows[key] = {
            "condition_runtime_seconds": float(payload.get("condition_runtime_seconds", 0.0)),
            "condition_runtime_minutes": float(payload.get("condition_runtime_minutes", 0.0)),
        }

    if runtime_rows:
        condition_metrics_df["condition_runtime_seconds"] = condition_metrics_df.apply(
            lambda row: runtime_rows.get(
                (row["content_config"], row["strategy_config"]),
                {},
            ).get("condition_runtime_seconds", 0.0),
            axis=1,
        )
        condition_metrics_df["condition_runtime_minutes"] = condition_metrics_df.apply(
            lambda row: runtime_rows.get(
                (row["content_config"], row["strategy_config"]),
                {},
            ).get("condition_runtime_minutes", 0.0),
            axis=1,
        )

    total_runtime_seconds = perf_counter() - run_start_time

    condition_metrics_csv = run_dir / "condition_metrics.csv"
    condition_metrics_jsonl = run_dir / "condition_metrics.jsonl"

    condition_metrics_df.to_csv(condition_metrics_csv, index=False)
    write_jsonl(condition_metrics_jsonl, condition_metrics_df.to_dict(orient="records"))

    overall = compute_metrics(results_df)

    write_json(run_dir / "overall_metrics.json", overall)
    write_json(run_dir / "condition_metrics.json", {"rows": condition_metrics_df.to_dict("records")})

    analysis_summary = build_analysis_artifacts(
        results_df=results_df,
        analysis_dir=analysis_dir,
    )

    run_metadata = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_path": config["dataset_path"],
        "num_samples": int(len(dataset)),
        "num_predictions": int(len(results_df)),
        "mock_mode": bool(mock_mode),
        "total_runtime_seconds": round(total_runtime_seconds, 3),
        "total_runtime_minutes": round(total_runtime_seconds / 60, 3),
        "total_runtime_human": _format_runtime(total_runtime_seconds),
        "content_configs": content_configs,
        "strategy_configs": strategy_configs,
        "overall_metrics": overall,
        "analysis_summary": analysis_summary,
        "paths": {
            "run_dir": str(run_dir),
            "response_dir": str(response_dir),
            "analysis_dir": str(analysis_dir),
            "master_csv": str(master_csv),
            "master_jsonl": str(master_jsonl),
            "condition_metrics_csv": str(condition_metrics_csv),
            "condition_metrics_jsonl": str(condition_metrics_jsonl),
        },
    }

    write_json(run_dir / "run_metadata.json", run_metadata)

    print("\n=== Run Completed ===")
    print(f"Run ID: {run_id}")
    print(f"Run directory: {run_dir}")
    print(f"Master results CSV: {master_csv}")
    print(f"Master results JSONL: {master_jsonl}")
    print(f"Metrics CSV: {condition_metrics_csv}")
    print(f"Metrics JSONL: {condition_metrics_jsonl}")
    print(f"Analysis dir: {analysis_dir}")
    print(f"Total runtime: {_format_runtime(total_runtime_seconds)}")
    print(f"Total runtime seconds: {total_runtime_seconds:.1f}")

    print("\nCondition Metrics:")

    if condition_metrics_df.empty:
        print("No metrics generated.")
    else:
        display_columns = [
            "content_config",
            "strategy_config",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "coverage",
            "parse_success_rate",
            "avg_latency_seconds",
            "condition_runtime_minutes",
        ]

        print(condition_metrics_df[display_columns].to_string(index=False))


def main() -> None:
    args = parse_args()

    config_path = Path(args.config).resolve()
    config = read_json(config_path)
    config_dir = config_path.parent

    run_experiment(
        config=config,
        max_samples=args.max_samples,
        mock_mode=bool(args.mock),
        config_dir=config_dir,
    )


if __name__ == "__main__":
    main()