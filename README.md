# An Empirical Study of PromptEngineering for Automated Patch Correctness Assessment

This repository contains the completed CS539 course project on LLM-based Automated Patch Correctness Assessment (APCA). The project studies whether a local code-focused large language model can distinguish genuinely correct Automated Program Repair (APR) patches from overfitting patches, and how prompt design affects that judgment.

## Project Summary

APR systems frequently generate patches that pass the available test suite but do not truly fix the bug. This project treats patch correctness assessment as a binary classification task:

- `correct`: the patch fixes the root cause and is likely to generalize
- `overfitting`: the patch satisfies limited tests without representing a true fix

The experiments use `qwen2.5-coder:7b` through Ollama and evaluate both prompt content and prompting strategy on enriched APR-Efficiency subsets derived from Defects4J bugs.

## Research Questions

- `RQ1`: How does the context included in a prompt affect APCA performance?
- `RQ2`: Given the best RQ1 content configuration, how do different prompting strategies affect APCA performance?

## Main Findings

### RQ1: Prompt Content

RQ1 compares 14 prompt-content configurations under a fixed `zero_shot` strategy on a balanced 200-sample subset.

- Best configuration on the 200-sample run: `patch_buggy_method`
- Accuracy: `0.640`
- Precision: `0.646`
- Recall: `0.620`
- F1: `0.633`

The same configuration remained best on the 366-sample robustness run:

- `patch_buggy_method`
- Accuracy: `0.631`
- Precision: `0.648`
- Recall: `0.574`
- F1: `0.609`

Across both runs, patch information combined with buggy-method context consistently outperformed test-only and passing-test-heavy prompt variants.

### RQ2: Prompting Strategy

RQ2 uses the best RQ1 content configuration, `patch_buggy_method`, and compares prompting strategies on the 200-sample subset.

- Best strategy on the 200-sample run: `zero_shot`
- Accuracy: `0.645`
- Precision: `0.649`
- Recall: `0.630`
- F1: `0.640`

Other 200-sample results:

- `cot`: F1 `0.615`
- `few_shot`: F1 `0.512`

On the 366-sample robustness run, `zero_shot` again produced the strongest F1:

- `zero_shot`: F1 `0.618`
- `cot`: F1 `0.607`
- `few_shot`: F1 `0.538`

Overall, the completed experiments suggest that careful context selection matters more than adding extra prompting complexity, and that `zero_shot` with the right code context is already competitive.

## Method Overview

The end-to-end workflow is:

```text
Dataset -> Prompt Builder -> LLM via Ollama -> Parser -> Evaluator -> Analysis
```

The pipeline supports:

- local inference through Ollama
- config-driven experiments
- deterministic settings with fixed seeds and temperature
- structured JSON output parsing
- per-condition metrics and runtime tracking
- per-sample response logging
- generated error-analysis artifacts

## Repository Structure

```text
configs/   Experiment configurations for RQ1, RQ2, and robustness runs
data/      Prepared APR-Efficiency datasets and intermediate enriched files
outputs/   Saved experiment runs, metrics, responses, and analysis artifacts
src/       Data preparation, experiment pipeline, and analysis code
```

Key source files:

- `src/main.py`: main experiment runner
- `src/prompt_builder.py`: prompt construction logic
- `src/llm_runner.py`: Ollama-based inference
- `src/parser.py`: model-output parsing
- `src/evaluator.py`: metric computation
- `src/analysis.py`: artifact generation
- `src/error_analysis.py`: post-hoc comparison scripts
- `src/prepare_apr_efficeincy.py`: APR-Efficiency preprocessing
- `src/prepare_subset.py`: balanced subset construction
- `src/enrich_apr_efficiency_with_defects4j.py`: failing-test enrichment
- `src/enrich_apr_efficiency_with_buggy_methods.py`: buggy-method enrichment
- `src/enrich_apr_efficiency_with_passing_tests.py`: passing-test enrichment

## Datasets

The project uses APR-Efficiency-derived data enriched with additional bug context needed for the prompt ablation study.

Important prepared files:

- `data/apr_efficiency_raw.csv`
- `data/apr_efficiency_enriched.csv`
- `data/apr_efficiency_enriched_with_methods.csv`
- `data/apr_efficiency_enriched_complete.csv`
- `data/processed/apr_efficiency_subset_200_balanced_complete.csv`
- `data/processed/apr_efficiency_subset_366_balanced_complete.csv`
- `data/processed/apr_efficiency_few_shot_pool_complete.csv`

The final processed datasets provide the prompt fields used by the experiments:

- `patch`
- `failing_test`
- `buggy_method`
- `passing_tests`
- `label`
- metadata such as project, bug id, and APR tool

## Requirements

- Python `3.10+`
- Ollama installed locally
- `qwen2.5-coder:7b` available in Ollama

Install dependencies with:

```powershell
python -m venv cs539
cs539\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
ollama pull qwen2.5-coder:7b
```

## Reproducing the Experiments

### RQ1

```powershell
python .\src\main.py --config .\configs\experiment_config_apr_efficiency_rq1.json
```

This run evaluates:

- `200` samples
- `14` content configurations
- `1` prompting strategy
- `2800` total predictions

### RQ2

```powershell
python .\src\main.py --config .\configs\experiment_config_apr_efficiency_rq2.json
```

This run evaluates:

- `200` samples
- `1` content configuration
- `3` prompting strategies
- `600` total predictions

### Robustness Runs

```powershell
python .\src\main.py --config .\configs\experiment_config_apr_efficiency_rq1_366.json
python .\src\main.py --config .\configs\experiment_config_apr_efficiency_rq2_366.json
```

There are also `370`-sample configuration files in `configs/` for additional robustness experiments.

### Smoke Test

```powershell
python .\src\main.py --config .\configs\experiment_config_apr_efficiency_rq1.json --max-samples 2
```

For a pipeline-only check without model calls:

```powershell
python .\src\main.py --config .\configs\experiment_config_apr_efficiency_rq1.json --max-samples 2 --mock
```

## Output Layout

Each experiment creates a run folder under `outputs/`, for example:

```text
outputs/apr_efficiency_rq1/apr_efficiency_rq1_20260502_031935/
```

Important artifacts include:

- `master_results.csv`: per-sample predictions and metadata
- `condition_metrics.json`: condition-level summary metrics
- `overall_metrics.json`: aggregate metrics
- `run_metadata.json`: reproducibility and path metadata
- `responses/`: saved model outputs for each sample
- `analysis/`: misclassifications, parse failures, and latency artifacts

## Error Analysis

After running RQ1 and RQ2, comparative error analysis can be generated with:

```powershell
python .\src\error_analysis.py `
  --rq1-results .\outputs\apr_efficiency_rq1\<RQ1_RUN_ID>\master_results.csv `
  --rq2-results .\outputs\apr_efficiency_rq2\<RQ2_RUN_ID>\master_results.csv `
  --output-dir .\outputs\error_analysis
```

This produces artifacts showing where specific content configurations or strategies helped or hurt performance.

## Reproducibility Notes

To reproduce the reported results, keep the following fixed:

- model: `qwen2.5-coder:7b`
- temperature: `0.0`
- random seed: `42`
- dataset/config pairing from `configs/`

The generated `run_metadata.json` files record the effective configuration for each run.

## Course Context

This repository was developed as the final project for `CS539 Automated Program Repair`. The final codebase reflects the completed implementation, execution, and analysis pipeline used in the project report.
