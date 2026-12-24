"""Prepare audited EEGMiner task-integration data before statistical analysis.

This script only organizes and validates the seed-level subject metrics used by
the planned ANOVA. It does not run any statistical test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


# User configuration. Relative paths are resolved from the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_ROOT = PROJECT_ROOT / "analysis_output"
IMBALANCED_FUSION_CSV = PROJECT_ROOT / "fusion_imbalanced" / "seed_level_fusion_metrics.csv"
BALANCED_FUSION_CSV = PROJECT_ROOT / "fusion_balanced" / "seed_level_fusion_metrics.csv"
OUTPUT_DIR = PROJECT_ROOT / "integration_input"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--analysis-root", type=Path, default=ANALYSIS_ROOT,
                    help="Directory containing the multi_seed analysis outputs.")
parser.add_argument("--imbalanced-fusion-csv", type=Path, default=IMBALANCED_FUSION_CSV)
parser.add_argument("--balanced-fusion-csv", type=Path, default=BALANCED_FUSION_CSV)
parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
args = parser.parse_args()
ANALYSIS_ROOT = args.analysis_root
OUTPUT_DIR = args.output_dir
OUTPUT_JSON = OUTPUT_DIR / "task_integration_anova_input.json"
OUTPUT_CSV = OUTPUT_DIR / "task_integration_anova_long_data.csv"

MODEL = "EEGMiner"
SEEDS = [511, 611, 711, 811, 911]
METRICS = ["balanced_accuracy", "asd_class_f2"]
SAMPLING_CONDITIONS = ["imbalanced", "balanced"]

COMPOSITIONS = {
    "fix_both_tasks": ["walk_fix", "dance_fix"],
    "ins_both_tasks": ["walk_ins", "dance_ins"],
    "exe_both_tasks": ["walk_exe", "dance_exe"],
    "fix_and_ins_both_tasks": ["walk_fix", "dance_fix", "walk_ins", "dance_ins"],
    "walk_all_phases": ["walk_fix", "walk_ins", "walk_exe"],
    "dance_all_phases": ["dance_fix", "dance_ins", "dance_exe"],
    "all_tasks": [
        "walk_fix",
        "dance_fix",
        "walk_ins",
        "dance_ins",
        "walk_exe",
        "dance_exe",
    ],
}

DECISION_FILES = {
    "imbalanced": args.imbalanced_fusion_csv,
    "balanced": args.balanced_fusion_csv,
}

POOLING_ROOTS = {
    condition: ANALYSIS_ROOT
    / "multi_seed"
    / f"multi_task_sliding_1_0p2_{condition}"
    for condition in SAMPLING_CONDITIONS
}

SINGLE_ROOTS = {
    condition: ANALYSIS_ROOT
    / "multi_seed"
    / f"single_task_sliding_1_0p2_{condition}"
    for condition in SAMPLING_CONDITIONS
}

FIX_ROOT = (
    ANALYSIS_ROOT
    / "multi_seed"
    / "single_task_non_sliding"
    / "full_channels_full_bands"
)


def normalize_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    if "asd_class_f2" not in frame.columns and "asd_f2" in frame.columns:
        frame = frame.rename(columns={"asd_f2": "asd_class_f2"})
    for metric in METRICS:
        frame[metric] = frame[metric].astype(float)
        if frame[metric].max() <= 1.0 + 1e-12:
            frame[metric] *= 100.0
    frame["seed"] = frame["seed"].astype(int)
    return frame


def validate_seed_rows(frame: pd.DataFrame, source: Path, context: str) -> pd.DataFrame:
    required = {"seed", "model_name", *METRICS}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{context}: missing {sorted(missing)} in {source}")
    frame = frame.loc[frame["model_name"] == MODEL].copy()
    if sorted(frame["seed"].tolist()) != SEEDS:
        raise ValueError(
            f"{context}: expected exactly seeds {SEEDS}, found "
            f"{sorted(frame['seed'].tolist())} in {source}"
        )
    if frame[METRICS].isna().any().any():
        raise ValueError(f"{context}: missing metric value in {source}")
    return frame.sort_values("seed").reset_index(drop=True)


def read_subject_seed_xlsx(path: Path, context: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_excel(path, sheet_name="Subject_Seed_Results")
    frame = normalize_metrics(frame)
    return validate_seed_rows(frame, path, context)


def single_task_path(condition: str, task: str) -> Path:
    if task.endswith("_fix"):
        return (
            FIX_ROOT
            / f"single_task_non_sliding_{task}_seed_comparison"
            / "seed_comparison_metrics.xlsx"
        )
    candidates = [
        path
        for path in SINGLE_ROOTS[condition].rglob("seed_comparison_metrics.xlsx")
        if task in path.parent.name
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one {condition} single-task file for {task}; found {candidates}"
        )
    return candidates[0]


def pooling_path(condition: str, composition: str) -> Path:
    candidates = [
        path
        for path in POOLING_ROOTS[condition].rglob("seed_comparison_metrics.xlsx")
        if path.parent.name.startswith(
            f"multi_task_sliding_1_0p2_{condition}_{composition}_ch14_"
        )
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one {condition} pooling file for {composition}; found {candidates}"
        )
    return candidates[0]


def load_single_tasks() -> tuple[dict, list[dict]]:
    lookup: dict[tuple[str, str], pd.DataFrame] = {}
    sources: list[dict] = []
    all_tasks = sorted({task for tasks in COMPOSITIONS.values() for task in tasks})
    for condition in SAMPLING_CONDITIONS:
        for task in all_tasks:
            path = single_task_path(condition, task)
            frame = read_subject_seed_xlsx(path, f"single task {condition}/{task}")
            lookup[(condition, task)] = frame.set_index("seed")[METRICS]
            sources.append(
                {
                    "data_role": "constituent_single_task",
                    "sampling_condition": condition,
                    "task_or_composition": task,
                    "strategy": "single_task",
                    "source_file": str(path),
                    "source_sheet": "Subject_Seed_Results",
                }
            )
    return lookup, sources


def select_references(single_lookup: dict) -> tuple[dict, list[dict]]:
    selected: dict[tuple[str, str, str], str] = {}
    rows: list[dict] = []
    for condition in SAMPLING_CONDITIONS:
        for composition, tasks in COMPOSITIONS.items():
            for metric in METRICS:
                means = {
                    task: float(single_lookup[(condition, task)][metric].mean())
                    for task in tasks
                }
                best_task = max(tasks, key=lambda task: (means[task], -tasks.index(task)))
                selected[(condition, composition, metric)] = best_task
                for task in tasks:
                    rows.append(
                        {
                            "sampling_condition": condition,
                            "task_composition": composition,
                            "metric": metric,
                            "constituent_task": task,
                            "five_seed_mean": means[task],
                            "selected_reference": task == best_task,
                        }
                    )
    return selected, rows


def load_decision_fusion() -> tuple[dict, list[dict]]:
    lookup: dict[tuple[str, str], pd.DataFrame] = {}
    sources: list[dict] = []
    for condition, path in DECISION_FILES.items():
        frame = normalize_metrics(pd.read_csv(path))
        frame = frame.loc[frame["model_name"] == MODEL].copy()
        expected = {(composition, seed) for composition in COMPOSITIONS for seed in SEEDS}
        actual = set(zip(frame["fusion_combination"], frame["seed"]))
        if actual != expected or frame.duplicated(["fusion_combination", "seed"]).any():
            raise ValueError(f"Decision-fusion key mismatch in {path}")
        for composition in COMPOSITIONS:
            subset = frame.loc[frame["fusion_combination"] == composition]
            lookup[(condition, composition)] = subset.set_index("seed")[METRICS].sort_index()
        sources.append(
            {
                "data_role": "integration_result",
                "sampling_condition": condition,
                "task_or_composition": "all seven compositions",
                "strategy": "decision_fusion",
                "source_file": str(path),
                "source_sheet": "CSV",
            }
        )
    return lookup, sources


def load_data_pooling() -> tuple[dict, list[dict]]:
    lookup: dict[tuple[str, str], pd.DataFrame] = {}
    sources: list[dict] = []
    for condition in SAMPLING_CONDITIONS:
        for composition in COMPOSITIONS:
            path = pooling_path(condition, composition)
            frame = read_subject_seed_xlsx(path, f"pooling {condition}/{composition}")
            lookup[(condition, composition)] = frame.set_index("seed")[METRICS]
            sources.append(
                {
                    "data_role": "integration_result",
                    "sampling_condition": condition,
                    "task_or_composition": composition,
                    "strategy": "data_pooling",
                    "source_file": str(path),
                    "source_sheet": "Subject_Seed_Results",
                }
            )
    return lookup, sources


single_lookup, single_sources = load_single_tasks()
reference_lookup, reference_rows = select_references(single_lookup)
fusion_lookup, fusion_sources = load_decision_fusion()
pooling_lookup, pooling_sources = load_data_pooling()

long_rows: list[dict] = []
for condition in SAMPLING_CONDITIONS:
    for seed in SEEDS:
        for composition, components in COMPOSITIONS.items():
            for strategy, lookup in [
                ("decision_fusion", fusion_lookup),
                ("data_pooling", pooling_lookup),
            ]:
                values = lookup[(condition, composition)].loc[seed]
                row = {
                    "sampling_condition": condition,
                    "seed": seed,
                    "task_composition": composition,
                    "strategy": strategy,
                    "component_count": len(components),
                    "components": ", ".join(components),
                    "include_within_sampling_anova": True,
                    "include_sampling_anova": composition != "fix_both_tasks",
                }
                for metric in METRICS:
                    reference_task = reference_lookup[(condition, composition, metric)]
                    reference_value = float(single_lookup[(condition, reference_task)].loc[seed, metric])
                    result_value = float(values[metric])
                    suffix = "ba" if metric == "balanced_accuracy" else "f2"
                    row[f"reference_task_{suffix}"] = reference_task
                    row[f"reference_{suffix}"] = reference_value
                    row[f"result_{suffix}"] = result_value
                    row[f"delta_{suffix}"] = result_value - reference_value
                long_rows.append(row)

long_frame = pd.DataFrame(long_rows).sort_values(
    ["sampling_condition", "seed", "task_composition", "strategy"]
).reset_index(drop=True)

key_columns = ["sampling_condition", "seed", "task_composition", "strategy"]
duplicate_count = int(long_frame.duplicated(key_columns).sum())
missing_count = int(long_frame.isna().sum().sum())

fix_rows = long_frame.loc[long_frame["task_composition"] == "fix_both_tasks"]
fix_pivot = fix_rows.pivot(
    index=["seed", "strategy"],
    columns="sampling_condition",
    values=["result_ba", "result_f2", "reference_ba", "reference_f2"],
)
fix_difference = float(
    (
        fix_pivot.xs("balanced", level=1, axis=1)
        - fix_pivot.xs("imbalanced", level=1, axis=1)
    )
    .abs()
    .to_numpy()
    .max()
)

summary_rows = []
for keys, group in long_frame.groupby(
    ["sampling_condition", "task_composition", "strategy"], sort=False
):
    condition, composition, strategy = keys
    summary_rows.append(
        {
            "sampling_condition": condition,
            "task_composition": composition,
            "strategy": strategy,
            "n_seeds": int(len(group)),
            "reference_task_ba": group["reference_task_ba"].iloc[0],
            "reference_ba_mean": float(group["reference_ba"].mean()),
            "result_ba_mean": float(group["result_ba"].mean()),
            "result_ba_sd": float(group["result_ba"].std(ddof=1)),
            "delta_ba_mean": float(group["delta_ba"].mean()),
            "reference_task_f2": group["reference_task_f2"].iloc[0],
            "reference_f2_mean": float(group["reference_f2"].mean()),
            "result_f2_mean": float(group["result_f2"].mean()),
            "result_f2_sd": float(group["result_f2"].std(ddof=1)),
            "delta_f2_mean": float(group["delta_f2"].mean()),
        }
    )

checks = {
    "expected_long_rows": 140,
    "actual_long_rows": int(len(long_frame)),
    "expected_rows_per_sampling": 70,
    "rows_per_sampling": {
        key: int(value)
        for key, value in long_frame.groupby("sampling_condition").size().to_dict().items()
    },
    "expected_rows_for_sampling_anova": 120,
    "actual_rows_for_sampling_anova": int(long_frame["include_sampling_anova"].sum()),
    "duplicate_key_rows": duplicate_count,
    "missing_values": missing_count,
    "fixation_balanced_imbalanced_max_abs_difference": fix_difference,
    "seed_set": sorted(long_frame["seed"].unique().tolist()),
    "composition_count": int(long_frame["task_composition"].nunique()),
    "strategy_count": int(long_frame["strategy"].nunique()),
}

failures = []
if len(long_frame) != 140:
    failures.append("long row count")
if any(value != 70 for value in checks["rows_per_sampling"].values()):
    failures.append("rows per sampling")
if checks["actual_rows_for_sampling_anova"] != 120:
    failures.append("sampling ANOVA row count")
if duplicate_count:
    failures.append("duplicate keys")
if missing_count:
    failures.append("missing values")
if fix_difference > 1e-10:
    failures.append("fixation sampling mismatch")
if checks["seed_set"] != SEEDS:
    failures.append("seed set")
if failures:
    raise ValueError(f"Data checks failed: {failures}; checks={checks}")

payload = {
    "metadata": {
        "purpose": "Audited input only; no ANOVA has been run.",
        "model": MODEL,
        "metrics": METRICS,
        "seeds": SEEDS,
        "sampling_conditions": SAMPLING_CONDITIONS,
        "task_compositions": COMPOSITIONS,
        "reference_rule": (
            "For each sampling condition, task composition, and metric, select the "
            "constituent single-task setting with the highest five-seed mean; use "
            "that same selected constituent's seed-matched value as the reference."
        ),
        "planned_within_sampling_design": (
            "Task composition (7) x integration strategy (2), repeated across five seeds, "
            "analyzed separately for imbalanced and balanced training."
        ),
        "planned_sampling_design": (
            "Integration cell (6 non-fixation compositions x 2 strategies) x sampling "
            "condition (2), repeated across five seeds. fix_both_tasks is excluded because "
            "balanced and imbalanced training inputs are identical."
        ),
    },
    "checks": checks,
    "reference_selection": reference_rows,
    "long_data": long_frame.to_dict("records"),
    "summary": summary_rows,
    "sources": single_sources + fusion_sources + pooling_sources,
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
long_frame.to_csv(OUTPUT_CSV, index=False)
print(
    json.dumps(
        {"output": str(OUTPUT_JSON), "long_data_csv": str(OUTPUT_CSV), "checks": checks},
        indent=2,
    )
)
