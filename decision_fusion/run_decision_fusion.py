"""Configurable decision fusion for subject-level single-task outputs.

This script reads existing out-of-fold subject-level probabilities. It does
not train models and does not modify source prediction workbooks.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# User configuration
# ---------------------------------------------------------------------------
# Set the parent directory containing the initialized runs and their test outputs.
INPUT_ROOT = Path(__file__).resolve().parents[1] / "output" / "single_task_sliding_1_0p2"
OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "output" / "decision_fusion_results"
SAMPLING_CONDITION = "both"  # "imbalanced", "balanced", or "both"

# Prediction format and the seven task combinations used by automatic discovery.
FUSION_CONFIG = {
    'prediction_sheet': 'Subject_Predictions',
    'probability_threshold': 0.5,
    'probability_sum_tolerance': 1e-05,
    'expected_subject_count': 34,
    'expected_fold_ids': ['m001', 'm002', 'm003', 'm004', 'm005'],
    'components': ['walk_fix', 'dance_fix', 'walk_ins', 'dance_ins', 'walk_exe', 'dance_exe'],
    "fusion_combinations": {
        'fix_both_tasks': ['walk_fix', 'dance_fix'],
        'ins_both_tasks': ['walk_ins', 'dance_ins'],
        'exe_both_tasks': ['walk_exe', 'dance_exe'],
        'fix_and_ins_both_tasks': ['walk_fix', 'dance_fix', 'walk_ins', 'dance_ins'],
        'walk_all_phases': ['walk_fix', 'walk_ins', 'walk_exe'],
        'dance_all_phases': ['dance_fix', 'dance_ins', 'dance_exe'],
        'all_tasks': ['walk_fix', 'dance_fix', 'walk_ins', 'dance_ins', 'walk_exe', 'dance_exe'],
    },
}

ANALYSIS_NAMES = {
    'imbalanced': 'Decision fusion with 1.0 s windows and 0.2 s stride',
    'balanced': 'Balanced EEGMiner decision fusion with 1.0 s windows and 0.2 s stride',
}

REQUIRED_COLUMNS = {
    "model_id",
    "subject_id",
    "class_name",
    "true_label",
    "MeanHCProbability",
    "MeanASDProbability",
}


COMBINATION_LABELS = {
    "fix_both_tasks": "Fixation Across Tasks",
    "ins_both_tasks": "Instruction Across Tasks",
    "exe_both_tasks": "Execution Across Tasks",
    "fix_and_ins_both_tasks": "Fixation and Instruction Across Tasks",
    "walk_all_phases": "Walking Across All Phases",
    "dance_all_phases": "Dancing Across All Phases",
    "all_tasks": "All Task-Phase Settings",
}

MODEL_LABELS = {
    "Oh_CNN": "Oh-CNN",
}

PAPER_MODEL_ORDER = [
    "EEGNet",
    "ShallowConvNet",
    "SCCNet",
    "MBSzEEGNet",
    "Oh_CNN",
    "FBCNet",
    "Conformer",
    "AttentionBaseNet",
    "CTNet",
    "EEGITNet",
    "EEGMiner",
    "EEGNeX",
    "EEGTCNet",
    "FBLightConvNet",
    "MSVTNet",
]


def load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    return config


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else float("nan")


def calculate_metrics(true_label: pd.Series, predicted_label: pd.Series) -> dict[str, float]:
    truth = true_label.astype(int)
    prediction = predicted_label.astype(int)

    tp = int(((truth == 1) & (prediction == 1)).sum())
    fn = int(((truth == 1) & (prediction == 0)).sum())
    tn = int(((truth == 0) & (prediction == 0)).sum())
    fp = int(((truth == 0) & (prediction == 1)).sum())

    sensitivity = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)
    asd_precision = safe_divide(tp, tp + fp)
    balanced_accuracy = (sensitivity + specificity) / 2
    accuracy = safe_divide(tp + tn, tp + tn + fp + fn)

    asd_f2 = safe_divide(5 * tp, 5 * tp + 4 * fn + fp)

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "asd_precision": asd_precision,
        "asd_f2": asd_f2,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "n_asd": tp + fn,
        "n_control": tn + fp,
    }


def read_and_validate_prediction(
    workbook: Path,
    sheet_name: str,
    expected_subject_count: int,
    expected_fold_ids: set[str],
    probability_tolerance: float,
) -> pd.DataFrame:
    if not workbook.is_file():
        raise FileNotFoundError(f"Prediction workbook not found: {workbook}")
    if workbook.stat().st_size == 0:
        raise ValueError(f"Prediction workbook is empty: {workbook}")

    frame = pd.read_excel(workbook, sheet_name=sheet_name)
    missing_columns = REQUIRED_COLUMNS - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Missing columns in {workbook}: {sorted(missing_columns)}")

    if len(frame) != expected_subject_count:
        raise ValueError(
            f"Expected {expected_subject_count} subject rows in {workbook}, found {len(frame)}."
        )
    if frame["subject_id"].nunique() != expected_subject_count:
        raise ValueError(f"Subject identifiers are missing or duplicated in {workbook}.")
    if frame["subject_id"].isna().any() or frame["true_label"].isna().any():
        raise ValueError(f"Missing subject identifiers or labels in {workbook}.")

    probability_columns = ["MeanHCProbability", "MeanASDProbability"]
    probabilities = frame[probability_columns].apply(pd.to_numeric, errors="coerce")
    if probabilities.isna().any().any():
        raise ValueError(f"Missing or non-numeric probabilities in {workbook}.")
    if ((probabilities < 0) | (probabilities > 1)).any().any():
        raise ValueError(f"Out-of-range probabilities in {workbook}.")

    probability_sum_error = (
        probabilities["MeanHCProbability"]
        + probabilities["MeanASDProbability"]
        - 1.0
    ).abs()
    if probability_sum_error.max() > probability_tolerance:
        raise ValueError(
            f"HC and ASD probabilities do not sum to one in {workbook}; "
            f"maximum error={probability_sum_error.max():.8g}."
        )

    fold_ids = set(frame["model_id"].astype(str))
    if fold_ids != expected_fold_ids:
        raise ValueError(
            f"Unexpected fold identifiers in {workbook}: {sorted(fold_ids)}; "
            f"expected {sorted(expected_fold_ids)}."
        )

    frame = frame.copy()
    frame["subject_id"] = frame["subject_id"].astype(str)
    frame["true_label"] = frame["true_label"].astype(int)
    frame["MeanHCProbability"] = probabilities["MeanHCProbability"]
    frame["MeanASDProbability"] = probabilities["MeanASDProbability"]
    return frame.sort_values("subject_id").reset_index(drop=True)


def perform_fusion(
    loaded: dict[tuple[str, int, str], pd.DataFrame],
    config: dict[str, Any],
    models: list[str],
    seeds: list[int],
    combinations: dict[str, list[str]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    threshold = float(config["probability_threshold"])
    prediction_rows: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []

    for model_name in models:
        for seed in seeds:
            for fusion_name, members in combinations.items():
                keys = [(model_name, int(seed), component) for component in members]
                if any(key not in loaded for key in keys):
                    continue
                base = loaded[(model_name, int(seed), members[0])][
                ["subject_id", "class_name", "true_label", "model_id"]
                ].copy()

                component_probability_columns: list[str] = []
                for component in members:
                    probability_column = f"{component}_ASD_probability"
                    component_probability_columns.append(probability_column)
                    probabilities = loaded[(model_name, int(seed), component)][
                        ["subject_id", "MeanASDProbability"]
                    ].rename(columns={"MeanASDProbability": probability_column})
                    base = base.merge(
                        probabilities,
                        on="subject_id",
                        how="inner",
                        validate="one_to_one",
                    )

                if len(base) != int(config["expected_subject_count"]):
                    raise ValueError(
                        "Subject count changed during fusion for "
                        f"model={model_name}, seed={seed}, combination={fusion_name}."
                    )

                base["fused_ASD_probability"] = base[component_probability_columns].mean(axis=1)
                base["fused_HC_probability"] = 1.0 - base["fused_ASD_probability"]
                base["predicted_label"] = (
                    base["fused_ASD_probability"] > threshold
                ).astype(int)
                base["correct"] = base["predicted_label"] == base["true_label"]
                base.insert(0, "fusion_combination", fusion_name)
                base.insert(0, "seed", int(seed))
                base.insert(0, "model_name", model_name)
                base["component_count"] = len(members)
                base["components"] = ";".join(members)

                prediction_rows.append(base)

                metrics = calculate_metrics(base["true_label"], base["predicted_label"])
                metric_rows.append(
                    {
                        "model_name": model_name,
                        "seed": int(seed),
                        "fusion_combination": fusion_name,
                        "component_count": len(members),
                        "components": ";".join(members),
                        **metrics,
                    }
                )

    combination_order = list(combinations)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    ordered_prediction_columns = [
        "model_name",
        "seed",
        "fusion_combination",
        "subject_id",
        "class_name",
        "true_label",
        "model_id",
        *[
            f"{component}_ASD_probability"
            for component in config["components"]
        ],
        "fused_ASD_probability",
        "fused_HC_probability",
        "predicted_label",
        "correct",
        "component_count",
        "components",
    ]
    predictions = predictions.reindex(columns=ordered_prediction_columns)
    predictions["fusion_combination"] = pd.Categorical(
        predictions["fusion_combination"],
        categories=combination_order,
        ordered=True,
    )
    predictions["model_name"] = pd.Categorical(
        predictions["model_name"], categories=models, ordered=True
    )
    predictions["seed"] = pd.Categorical(
        predictions["seed"], categories=seeds, ordered=True
    )
    predictions = predictions.sort_values(
        ["fusion_combination", "model_name", "seed", "subject_id"]
    ).reset_index(drop=True)

    seed_metrics = pd.DataFrame(metric_rows)
    seed_metrics["fusion_combination"] = pd.Categorical(
        seed_metrics["fusion_combination"],
        categories=combination_order,
        ordered=True,
    )
    seed_metrics["model_name"] = pd.Categorical(
        seed_metrics["model_name"], categories=models, ordered=True
    )
    seed_metrics["seed"] = pd.Categorical(
        seed_metrics["seed"], categories=seeds, ordered=True
    )
    seed_metrics = seed_metrics.sort_values(
        ["fusion_combination", "model_name", "seed"]
    ).reset_index(drop=True)

    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
        "asd_precision",
        "asd_f2",
    ]
    summary = (
        seed_metrics.groupby(
            ["fusion_combination", "model_name"], sort=False, observed=True
        )[metric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        column if isinstance(column, str) else "_".join(part for part in column if part)
        for column in summary.columns.to_flat_index()
    ]
    summary["fusion_combination"] = pd.Categorical(
        summary["fusion_combination"],
        categories=combination_order,
        ordered=True,
    )
    summary["model_name"] = pd.Categorical(
        summary["model_name"], categories=models, ordered=True
    )
    summary = summary.sort_values(
        ["fusion_combination", "model_name"]
    ).reset_index(drop=True)
    return predictions, seed_metrics, summary


def add_display_labels(frame: pd.DataFrame) -> pd.DataFrame:
    export = frame.copy()
    export["fusion_combination"] = export["fusion_combination"].astype(str)
    export["model_name"] = export["model_name"].astype(str)
    export.insert(
        export.columns.get_loc("fusion_combination") + 1,
        "fusion_combination_label",
        export["fusion_combination"].map(
            lambda value: COMBINATION_LABELS.get(
                value, value.replace("_", " ").title()
            )
        ),
    )
    export.insert(
        export.columns.get_loc("model_name") + 1,
        "model_display_name",
        export["model_name"].map(lambda value: MODEL_LABELS.get(value, value)),
    )
    return export


def write_excel_results(
    output_path: Path,
    summary: pd.DataFrame,
    seed_metrics: pd.DataFrame,
    predictions: pd.DataFrame,
) -> None:
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        add_display_labels(summary).to_excel(
            writer, sheet_name="Summary", index=False
        )
        add_display_labels(seed_metrics).to_excel(
            writer, sheet_name="Seed_Metrics", index=False
        )
        add_display_labels(predictions).to_excel(
            writer, sheet_name="Subject_Predictions", index=False
        )


def write_validation_report(
    output_path: Path,
    config_path: Path,
    analysis_name: str,
    input_roots: dict[str, Path],
    component_roots: dict[str, str],
    validation_rows: list[dict[str, Any]],
) -> None:
    report = {
        "status": "valid",
        "analysis_name": analysis_name,
        "config": str(config_path.resolve()),
        "input_roots": {
            alias: str(path.resolve()) for alias, path in input_roots.items()
        },
        "component_input_roots": component_roots,
        "validated_runs": len(validation_rows),
        "runs": validation_rows,
    }
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)


def latex_escape(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(character, character) for character in value)


def format_mean_std(mean: float, std: float, bold: bool = False) -> str:
    if pd.isna(std):
        text = f"{mean * 100:.1f}"
    else:
        text = f"{mean * 100:.1f} $\\pm$ {std * 100:.1f}"
    return f"\\textbf{{{text}}}" if bold else text


def write_supplementary_latex_table(
    summary: pd.DataFrame, output_path: Path, analysis_name: str
) -> None:
    lines = [
        r"\subsection*{Complete Single-Task Decision-Fusion Results}",
        "",
        (
            "The following tables report complete subject-level results for "
            "probability-based decision fusion for "
            f"{analysis_name}. Values are mean $\\pm$ standard deviation "
            "across the selected random seeds."
        ),
        "",
    ]

    available_models = set(summary["model_name"].astype(str))
    model_order = [name for name in PAPER_MODEL_ORDER if name in available_models]
    model_order.extend(sorted(available_models - set(model_order)))
    available_combinations = set(summary["fusion_combination"].astype(str))
    combination_order = [
        name for name in COMBINATION_LABELS if name in available_combinations
    ]
    combination_order.extend(
        sorted(available_combinations - set(combination_order))
    )

    for combination in combination_order:
        combination_rows = summary[
            summary["fusion_combination"] == combination
        ].copy()
        combination_rows["_model_order"] = combination_rows["model_name"].map(
            {name: index for index, name in enumerate(model_order)}
        )
        combination_rows = combination_rows.sort_values("_model_order")
        best_ba = combination_rows["balanced_accuracy_mean"].max()
        best_f2 = combination_rows["asd_f2_mean"].max()
        combination_label = COMBINATION_LABELS.get(
            combination, combination.replace("_", " ").title()
        )

        lines.extend(
            [
                r"\begin{table}[p]",
                r"\centering",
                (
                    "\\caption{Complete subject-level probability-based "
                    f"decision-fusion performance: {latex_escape(combination_label)}. "
                    "Values are mean $\\pm$ standard deviation across the selected "
                    "random seeds. Bold values indicate the highest mean balanced "
                    "accuracy or ASD-class F2 score.}"
                ),
                f"\\label{{tab:supp-decision-fusion-{combination.replace('_', '-')}}}",
                r"\scriptsize",
                r"\setlength{\tabcolsep}{5pt}",
                r"\resizebox{\textwidth}{!}{%",
                r"\begin{tabular}{lcccc}",
                r"\toprule",
                (
                    r"\textbf{Model} & \textbf{BA (\%)} & "
                    r"\textbf{Sens. (\%)} & \textbf{Spec. (\%)} & "
                    r"\textbf{ASD F2 (\%)} \\"
                ),
                r"\midrule",
            ]
        )

        for _, row in combination_rows.iterrows():
            model_name = str(row["model_name"])
            display_model = MODEL_LABELS.get(model_name, model_name)
            ba = format_mean_std(
                row["balanced_accuracy_mean"],
                row["balanced_accuracy_std"],
                bold=math.isclose(row["balanced_accuracy_mean"], best_ba),
            )
            sensitivity = format_mean_std(
                row["sensitivity_mean"], row["sensitivity_std"]
            )
            specificity = format_mean_std(
                row["specificity_mean"], row["specificity_std"]
            )
            f2 = format_mean_std(
                row["asd_f2_mean"],
                row["asd_f2_std"],
                bold=math.isclose(row["asd_f2_mean"], best_f2),
            )
            lines.append(
                f"{latex_escape(display_model)} & {ba} & {sensitivity} & "
                f"{specificity} & {f2} \\\\"
            )

        lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}",
                r"}",
                r"\end{table}",
                r"\clearpage",
                "",
            ]
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def iter_run_configs(root: Path):
    for directory, children, _ in os.walk(root):
        config_file = Path(directory) / "config" / "pipeline_config.json"
        if config_file.is_file():
            children.clear()
            yield config_file


def discover_predictions(
    root: Path, sampling_condition: str = "both",
) -> dict[str, dict[tuple[str, int, str], Path]]:
    if not root.is_dir():
        raise FileNotFoundError(f"INPUT_ROOT does not exist: {root}")
    discovered: dict[str, dict[tuple[str, int, str], Path]] = {
        "imbalanced": {},
        "balanced": {},
    }
    for config_file in sorted(iter_run_configs(root)):
        run_root = config_file.parent.parent
        config = load_config(config_file)
        task = config.get("task", {})
        if "source_task_group" in task or "target_task_group" in task:
            continue
        component = task.get("task_group")
        if component not in FUSION_CONFIG["components"]:
            continue
        dataset = config["dataset"]
        if dataset.get("window_sec") != 1.0:
            continue
        if not component.endswith("_fix") and dataset.get("step_sec") != 0.2:
            continue
        if any(dataset.get(f"selected_{field}") != dataset.get(f"full_{field}") for field in ("channels", "bands")):
            continue
        training = config["training"]
        strategy = (training.get("sampling_config") or {}).get("strategy")
        if strategy not in (None, "one_random_segment_per_trial"):
            continue
        condition = "balanced" if strategy else "imbalanced"
        shared_fixation = sampling_condition == "balanced" and component.endswith("_fix")
        if sampling_condition not in ("both", condition) and not shared_fixation:
            continue
        for workbook in sorted(run_root.glob("*/test/*_test_predictions.xlsx")):
            model = workbook.parent.parent.name
            if workbook.name != f"{model}_test_predictions.xlsx":
                continue
            key = (model, int(training["seed"]), component)
            if key in discovered[condition]:
                raise ValueError(
                    f"Multiple {condition} inputs for {key}: "
                    f"{discovered[condition][key]} and {workbook}. "
                    "Set INPUT_ROOT to a directory containing one matching run per input."
                )
            discovered[condition][key] = workbook
    return discovered


def run_from_input_root(
    input_root: Path,
    output_root: Path,
    *,
    sampling_condition: str = "both",
    validate_only: bool = False,
) -> None:
    if sampling_condition not in {"imbalanced", "balanced", "both"}:
        raise ValueError("SAMPLING_CONDITION must be 'imbalanced', 'balanced', or 'both'.")
    discovered = discover_predictions(input_root, sampling_condition)
    completed = False
    for condition, inputs in discovered.items():
        if sampling_condition not in ("both", condition):
            continue
        if condition == "balanced":
            for key, workbook in discovered["imbalanced"].items():
                if key[2].endswith("_fix"):
                    inputs.setdefault(key, workbook)
        if not inputs:
            continue
        config = {**FUSION_CONFIG, "analysis_name": ANALYSIS_NAMES[condition]}
        combinations = config["fusion_combinations"]
        candidate_pairs = sorted({(model, seed) for model, seed, _ in inputs})
        jobs = []
        required = set()
        for model, seed in candidate_pairs:
            available = {component for component in config["components"] if (model, seed, component) in inputs}
            runnable = [name for name, members in combinations.items() if set(members) <= available]
            print(f"{condition} | {model} | seed {seed}: {', '.join(runnable) or 'no complete combinations'}")
            for name in runnable:
                keys = [(model, seed, component) for component in combinations[name]]
                jobs.append(keys)
                required.update(keys)
        if not required:
            continue
        loaded = {}
        validation_rows = []
        for model, seed, component in sorted(required):
            workbook = inputs[model, seed, component]
            loaded[model, seed, component] = read_and_validate_prediction(
                workbook, config["prediction_sheet"], config["expected_subject_count"],
                set(config["expected_fold_ids"]), config["probability_sum_tolerance"],
            )
            validation_rows.append({
                "model_name": model, "seed": seed, "component": component,
                "workbook": str(workbook), "status": "valid",
            })
        alignment_columns = ["subject_id", "true_label", "model_id"]
        for keys in jobs:
            reference = loaded[keys[0]][alignment_columns]
            for key in keys[1:]:
                if not loaded[key][alignment_columns].equals(reference):
                    raise ValueError(f"Participants, labels, or test folds do not align: {keys[0]} and {key}")
        if validate_only:
            print(f"{condition}: validated {len(loaded)} inputs for {len(jobs)} combinations")
            completed = True
            continue

        output_dir = output_root / f"decision_fusion_{condition}"
        predictions, seed_metrics, summary = perform_fusion(
            loaded, config, sorted({key[0] for key in required}),
            sorted({key[1] for key in required}), combinations,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        write_validation_report(
            output_dir / "validation_report.json", Path(__file__).resolve(),
            config["analysis_name"], {"input_root": input_root}, {}, validation_rows,
        )
        save_fusion_outputs(output_dir, config, predictions, seed_metrics, summary)
        completed = True
    if not completed:
        raise ValueError(
            f"No complete decision-fusion combinations for {sampling_condition} found under {input_root}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true",
                        help="Check the inputs without writing fusion results.")
    args = parser.parse_args()
    run_from_input_root(
        INPUT_ROOT.resolve(),
        OUTPUT_ROOT.resolve(),
        sampling_condition=SAMPLING_CONDITION,
        validate_only=args.validate_only,
    )


def save_fusion_outputs(output_dir, config, predictions, seed_metrics, summary):
    predictions.to_csv(
        output_dir / "subject_level_fusion_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    seed_metrics.to_csv(
        output_dir / "seed_level_fusion_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary.to_csv(
        output_dir / "fusion_metric_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    write_supplementary_latex_table(
        summary=summary,
        output_path=output_dir / "supplementary_decision_fusion_table.tex",
        analysis_name=config.get("analysis_name", "selected single-task models"),
    )
    write_excel_results(
        output_path=output_dir / "decision_fusion_results.xlsx",
        summary=summary,
        seed_metrics=seed_metrics,
        predictions=predictions,
    )
    print(f"Fusion completed. Results written to: {output_dir}")


if __name__ == "__main__":
    main()
