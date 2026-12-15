"""Aggregate cross-task test metrics across random seeds.

Runs are grouped from fields stored in ``pipeline_config.json`` rather than
from folder names.  Source model configuration is read from ``source.run_root``
and test metrics are read from the cross-task result folder.  The source
stride is retained for auditing but is not used as a grouping field because
it is not applied by the single-task non-sliding source experiments.
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.compare_test_results import METRIC_COLUMNS


# ---------------------------------------------------------------------------
# User configuration
# ---------------------------------------------------------------------------

INPUT_ROOT = Path(
    "/mnt/home/2024/poshiang/ASD_v1/output/cross_task_generalization_1_0p2_balanced"
)
OUTPUT_ROOT = Path(
    "/mnt/home/2024/poshiang/ASD_v1/analysis_output/"
    "cross_task_generalization_balanced/multi_seed_task_pair"
)

# Empty means use every tested model discovered in each run.
MODEL_NAMES = [
    # "EEGMiner",
]

EXPECTED_SEEDS = [511, 611, 711, 811, 911]
REQUIRE_ALL_EXPECTED_SEEDS = False


LEVEL_SHEETS = {
    "segment": "Segment",
    "trial": "Trial",
    "subject": "Subject",
}

SEED_RESULT_COLUMNS = [
    "source_task_group",
    "target_task_group",
    "run_name",
    "seed",
    "model_name",
    "source_window_sec",
    "source_step_sec",
    "target_window_sec",
    "target_step_sec",
]

MEAN_STD_CONTEXT_COLUMNS = [
    "source_task_group",
    "target_task_group",
    "model_name",
    "n_seeds",
    "seeds",
]


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def format_decimal(value):
    return f"{float(value):g}".replace(".", "p")


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_")


def get_source_pipeline_config(pipeline_config):
    source_config_path_value = pipeline_config.get("source", {}).get(
        "pipeline_config_path"
    )
    if source_config_path_value:
        source_config_path = Path(source_config_path_value)
    else:
        source_run_root = pipeline_config.get("source", {}).get("run_root")
        if not source_run_root:
            raise ValueError("Cross-task config does not contain source.run_root.")
        source_config_path = (
            Path(source_run_root) / "config" / "pipeline_config.json"
        )

    if not source_config_path.is_file():
        raise FileNotFoundError(
            f"Source pipeline config not found: {source_config_path}"
        )
    return source_config_path, load_json(source_config_path)


def discover_cross_task_runs(input_root):
    input_root = Path(input_root).expanduser().resolve()
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input root does not exist: {input_root}")

    runs = []
    for pipeline_config_path in sorted(
        input_root.rglob("config/pipeline_config.json"),
        key=lambda path: str(path),
    ):
        pipeline_config = load_json(pipeline_config_path)
        if (
            pipeline_config.get("run", {}).get("experiment_type")
            != "cross_task_generalization"
        ):
            continue
        runs.append(
            {
                "run_root": pipeline_config_path.parent.parent.resolve(),
                "pipeline_config_path": pipeline_config_path.resolve(),
                "pipeline_config": pipeline_config,
            }
        )

    if not runs:
        raise ValueError(f"No cross-task runs found under: {input_root}")
    return runs


def discover_tested_models(run_root):
    discovered = []
    for model_root in sorted(
        path for path in Path(run_root).iterdir() if path.is_dir()
    ):
        model_name = model_root.name
        metrics_path = model_root / "test" / f"{model_name}_test_metrics.xlsx"
        if metrics_path.is_file():
            discovered.append(model_name)

    if MODEL_NAMES:
        selected = [name for name in MODEL_NAMES if name in discovered]
    else:
        selected = discovered
    return selected


def build_experiment_context(run_info):
    pipeline_config = run_info["pipeline_config"]
    task_config = pipeline_config.get("task", {})
    source_task_group = task_config.get("source_task_group")
    target_task_group = task_config.get("target_task_group")
    if not source_task_group or not target_task_group:
        raise ValueError(
            f"Missing source/target task fields: {run_info['pipeline_config_path']}"
        )

    source_pipeline_config_path, source_config = get_source_pipeline_config(
        pipeline_config
    )
    source_dataset = source_config["dataset"]
    target_dataset = pipeline_config["dataset"]
    selected_channels = target_dataset.get("selected_channels", [])
    split_condition = pipeline_config.get("split_condition")
    asd_weight_multiplier = pipeline_config["training"].get(
        "asd_weight_multiplier", 1.0
    )

    experiment_key = "_".join(
        [
            f"train-{source_task_group}",
            f"test-{target_task_group}",
            f"ch{len(selected_channels)}",
            f"source-win{format_decimal(source_dataset['window_sec'])}",
            (
                f"target-win{format_decimal(target_dataset['window_sec'])}-"
                f"step{format_decimal(target_dataset['step_sec'])}"
            ),
            f"split{split_condition}",
            f"weight{format_decimal(asd_weight_multiplier)}",
        ]
    )

    return {
        "experiment_key": experiment_key,
        "source_task_group": source_task_group,
        "target_task_group": target_task_group,
        "run_name": pipeline_config["run"]["run_name"],
        "run_root": run_info["run_root"],
        "pipeline_config_path": run_info["pipeline_config_path"],
        "source_run_root": Path(pipeline_config["source"]["run_root"]),
        "source_pipeline_config_path": source_pipeline_config_path,
        "seed": int(pipeline_config["training"]["seed"]),
        "source_window_sec": float(source_dataset["window_sec"]),
        "source_step_sec": float(source_dataset["step_sec"]),
        "target_window_sec": float(target_dataset["window_sec"]),
        "target_step_sec": float(target_dataset["step_sec"]),
        "split_condition": split_condition,
        "asd_weight_multiplier": float(asd_weight_multiplier),
        "n_splits": len(pipeline_config["split_plan"]),
    }


def load_model_context(experiment_context, model_name):
    source_model_root = experiment_context["source_run_root"] / model_name
    source_model_config_path = (
        source_model_root / "config" / "model_config.json"
    )
    if not source_model_config_path.is_file():
        raise FileNotFoundError(
            f"Source model config not found: {source_model_config_path}"
        )

    source_model_config = load_json(source_model_config_path)
    fixed_params = source_model_config.get("fixed_params") or {}
    metrics_path = (
        experiment_context["run_root"]
        / model_name
        / "test"
        / f"{model_name}_test_metrics.xlsx"
    )
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Test metrics not found: {metrics_path}")

    return {
        **experiment_context,
        "model_name": model_name,
        "source_model_root": source_model_root,
        "source_model_config_path": source_model_config_path,
        "metrics_path": metrics_path,
        "fixed_lr": fixed_params.get("lr"),
        "fixed_batch_size": fixed_params.get("batch_size"),
    }


def load_metric_rows(model_context):
    metrics_df = pd.read_excel(
        model_context["metrics_path"], sheet_name="Overall_Metrics"
    )
    rows = []
    for _, metric_row in metrics_df.iterrows():
        row = {
            key: value
            for key, value in model_context.items()
            if not isinstance(value, Path)
        }
        for column in metric_row.index:
            row[column] = metric_row[column]

        # Support both older and newer test outputs.
        if "asd_f2" not in row or pd.isna(row["asd_f2"]):
            tp = float(row.get("tp", 0))
            fp = float(row.get("fp", 0))
            fn = float(row.get("fn", 0))
            denominator = (5 * tp) + (4 * fn) + fp
            row["asd_f2"] = (5 * tp / denominator) if denominator else 0.0
        row["balance_gap"] = abs(
            float(row.get("sensitivity", 0))
            - float(row.get("specificity", 0))
        )
        rows.append(row)
    return rows


def build_seed_table(group_df, level):
    level_df = group_df[group_df["level"] == level].copy()
    level_df = level_df.sort_values(
        by=["seed", "model_name", "run_name"],
        ascending=[True, True, True],
    )
    columns = [
        column
        for column in SEED_RESULT_COLUMNS + METRIC_COLUMNS
        if column in level_df.columns
    ]
    return level_df[columns]


def build_mean_std_table(seed_df):
    summary_rows = []
    for model_name, model_df in seed_df.groupby("model_name", dropna=False):
        row = {
            "source_task_group": model_df["source_task_group"].iloc[0],
            "target_task_group": model_df["target_task_group"].iloc[0],
            "model_name": model_name,
            "n_seeds": int(model_df["seed"].nunique()),
            "seeds": ", ".join(
                str(seed) for seed in sorted(model_df["seed"].unique())
            ),
        }
        for metric in METRIC_COLUMNS:
            if metric not in model_df.columns:
                continue
            row[f"{metric}_mean"] = model_df[metric].mean()
            row[f"{metric}_std"] = model_df[metric].std()
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    if summary_df.empty:
        return summary_df

    sort_columns = [
        column
        for column in [
            "balanced_accuracy_mean",
            "asd_f2_mean",
            "macro_f1_mean",
        ]
        if column in summary_df.columns
    ]
    if sort_columns:
        summary_df = summary_df.sort_values(
            by=sort_columns,
            ascending=[False] * len(sort_columns),
        )

    metric_columns = []
    for metric in METRIC_COLUMNS:
        for suffix in ["mean", "std"]:
            column = f"{metric}_{suffix}"
            if column in summary_df.columns:
                metric_columns.append(column)
    columns = [
        column
        for column in MEAN_STD_CONTEXT_COLUMNS + metric_columns
        if column in summary_df.columns
    ]
    return summary_df[columns]


def build_run_check(group_contexts):
    rows = []
    seen = set()
    for context in sorted(
        group_contexts,
        key=lambda item: (item["seed"], item["run_name"], item["model_name"]),
    ):
        key = (context["run_name"], context["model_name"])
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "run_name": context["run_name"],
                "run_root": str(context["run_root"]),
                "source_task_group": context["source_task_group"],
                "target_task_group": context["target_task_group"],
                "seed": context["seed"],
                "model_name": context["model_name"],
                "source_run_root": str(context["source_run_root"]),
                "source_window_sec": context["source_window_sec"],
                "source_step_sec": context["source_step_sec"],
                "target_window_sec": context["target_window_sec"],
                "target_step_sec": context["target_step_sec"],
                "metrics_path": str(context["metrics_path"]),
            }
        )
    return pd.DataFrame(rows)


def save_group(group_key, group_rows, group_contexts, output_root):
    first_context = group_contexts[0]
    output_name = safe_name(
        f"{group_key}_seed_comparison"
    )
    output_dir = Path(output_root) / output_name
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.DataFrame(group_rows)
    metrics_path = output_dir / "cross_task_seed_comparison_metrics.xlsx"
    run_check_df = build_run_check(group_contexts)
    with pd.ExcelWriter(metrics_path, engine="openpyxl") as writer:
        for level, sheet_prefix in LEVEL_SHEETS.items():
            seed_table = build_seed_table(metrics_df, level)
            mean_std_table = build_mean_std_table(seed_table)
            seed_table.to_excel(
                writer,
                sheet_name=f"{sheet_prefix}_Seed_Results",
                index=False,
            )
            mean_std_table.to_excel(
                writer,
                sheet_name=f"{sheet_prefix}_Mean_Std",
                index=False,
            )
        run_check_df.to_excel(writer, sheet_name="Run_Check", index=False)

    seeds = sorted({int(context["seed"]) for context in group_contexts})
    source_steps = sorted(
        {float(context["source_step_sec"]) for context in group_contexts}
    )
    missing_seeds = sorted(set(EXPECTED_SEEDS) - set(seeds))
    if REQUIRE_ALL_EXPECTED_SEEDS and missing_seeds:
        raise ValueError(
            f"Missing expected seeds for {group_key}: {missing_seeds}"
        )

    config = {
        "experiment_key": group_key,
        "source_task_group": first_context["source_task_group"],
        "target_task_group": first_context["target_task_group"],
        "models": sorted(
            {context["model_name"] for context in group_contexts}
        ),
        "seeds": seeds,
        "source_step_sec_values": source_steps,
        "source_step_sec_used_for_grouping": False,
        "missing_expected_seeds": missing_seeds,
        "output_dir": str(output_dir),
        "metrics_path": str(metrics_path),
        "sources": [
            {
                "run_root": str(context["run_root"]),
                "source_run_root": str(context["source_run_root"]),
                "model_name": context["model_name"],
                "seed": context["seed"],
                "metrics_path": str(context["metrics_path"]),
                "pipeline_config_path": str(
                    context["pipeline_config_path"]
                ),
                "source_model_config_path": str(
                    context["source_model_config_path"]
                ),
            }
            for context in group_contexts
        ],
    }
    config_path = output_dir / "comparison_config.json"
    write_json(config_path, config)
    return {
        "experiment_key": group_key,
        "output_dir": output_dir,
        "metrics_path": metrics_path,
        "config_path": config_path,
        "seeds": seeds,
        "missing_seeds": missing_seeds,
        "source_steps": source_steps,
    }


def compare_cross_task_across_seeds(input_root, output_root):
    groups = {}
    for run_info in discover_cross_task_runs(input_root):
        experiment_context = build_experiment_context(run_info)
        model_names = discover_tested_models(experiment_context["run_root"])
        for model_name in model_names:
            model_context = load_model_context(
                experiment_context, model_name
            )
            group = groups.setdefault(
                experiment_context["experiment_key"],
                {"rows": [], "contexts": []},
            )
            group["rows"].extend(load_metric_rows(model_context))
            group["contexts"].append(model_context)

    if not groups:
        raise ValueError(
            "Cross-task runs were found, but no completed model metrics matched "
            "the selected MODEL_NAMES."
        )

    results = []
    for group_key in sorted(groups):
        group = groups[group_key]
        results.append(
            save_group(
                group_key=group_key,
                group_rows=group["rows"],
                group_contexts=group["contexts"],
                output_root=output_root,
            )
        )
    return results


def main():
    results = compare_cross_task_across_seeds(
        input_root=INPUT_ROOT,
        output_root=OUTPUT_ROOT,
    )
    print("========== CROSS-TASK MULTI-SEED SUMMARY ==========")
    print(f"Groups summarized: {len(results)}")
    for result in results:
        print(
            f" - {result['experiment_key']} | "
            f"seeds={result['seeds']} | "
            f"missing={result['missing_seeds']} | "
            f"source_steps={result['source_steps']}"
        )
        print(f"   Metrics: {result['metrics_path']}")


if __name__ == "__main__":
    main()
