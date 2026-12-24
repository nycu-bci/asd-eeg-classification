"""Configurable decision fusion for subject-level single-task outputs.

This script reads existing out-of-fold subject-level probabilities. It does
not train models and does not modify source prediction workbooks.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# User configuration
# ---------------------------------------------------------------------------
# Edit only this section for the usual workflow, then run:
#     python decision_fusion/run_decision_fusion.py
ACTIVE_CONFIGURATION = "imbalanced"  # "imbalanced" or "balanced"

FIXATION_INPUT_ROOT = Path("/path/to/single_task_non_sliding")
IMBALANCED_TEMPORAL_INPUT_ROOT = Path("/path/to/single_task_sliding_1_0p2")
BALANCED_TEMPORAL_INPUT_ROOT = Path("/path/to/single_task_sliding_1_0p2_balanced")

OUTPUT_DIRS = {
    "imbalanced": Path("/path/to/decision_fusion_imbalanced"),
    "balanced": Path("/path/to/decision_fusion_balanced"),
}

VALIDATE_ONLY = False


EMBEDDED_CONFIGS = {
    "imbalanced": json.loads(r'''{
  "analysis_name": "Decision fusion with 1.0 s windows and 0.2 s stride",
  "models": [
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
    "MSVTNet"
  ],
  "prediction_workbook_template": "{model_name}/test/{model_name}_test_predictions.xlsx",
  "prediction_sheet": "Subject_Predictions",
  "probability_threshold": 0.5,
  "probability_sum_tolerance": 0.00001,
  "expected_subject_count": 34,
  "expected_fold_ids": ["m001", "m002", "m003", "m004", "m005"],
  "seeds": [511, 611, 711, 811, 911],
  "components": [
    "walk_fix",
    "dance_fix",
    "walk_ins",
    "dance_ins",
    "walk_exe",
    "dance_exe"
  ],
  "component_input_roots": {
    "walk_fix": "fixation",
    "dance_fix": "fixation",
    "walk_ins": "temporal",
    "dance_ins": "temporal",
    "walk_exe": "temporal",
    "dance_exe": "temporal"
  },
  "component_run_name_tokens": {
    "walk_fix": "win1-step1",
    "dance_fix": "win1-step1",
    "walk_ins": "win1-step0p2",
    "dance_ins": "win1-step0p2",
    "walk_exe": "win1-step0p2",
    "dance_exe": "win1-step0p2"
  },
  "fusion_combinations": {
    "fix_both_tasks": ["walk_fix", "dance_fix"],
    "ins_both_tasks": ["walk_ins", "dance_ins"],
    "exe_both_tasks": ["walk_exe", "dance_exe"],
    "fix_and_ins_both_tasks": [
      "walk_fix",
      "dance_fix",
      "walk_ins",
      "dance_ins"
    ],
    "walk_all_phases": ["walk_fix", "walk_ins", "walk_exe"],
    "dance_all_phases": ["dance_fix", "dance_ins", "dance_exe"],
    "all_tasks": [
      "walk_fix",
      "dance_fix",
      "walk_ins",
      "dance_ins",
      "walk_exe",
      "dance_exe"
    ]
  },
  "run_manifest": {
    "911": {
      "walk_fix": "20260917_215411_walk_fix_ch14_win1-step1_seed911",
      "dance_fix": "20260917_221227_dance_fix_ch14_win1-step1_seed911",
      "walk_ins": "20260918_124418_walk_ins_ch14_win1-step0p2_seed911",
      "dance_ins": "20260918_140725_dance_ins_ch14_win1-step0p2_seed911",
      "walk_exe": "20260918_133631_walk_exe_ch14_win1-step0p2_seed911",
      "dance_exe": "20260918_142200_dance_exe_ch14_win1-step0p2_seed911"
    },
    "811": {
      "walk_fix": "20260930_145521_walk_fix_ch14_win1-step1_seed811",
      "dance_fix": "20260930_145530_dance_fix_ch14_win1-step1_seed811",
      "walk_ins": "20261001_114429_walk_ins_ch14_win1-step0p2_seed811",
      "dance_ins": "20261001_114438_dance_ins_ch14_win1-step0p2_seed811",
      "walk_exe": "20261001_114446_walk_exe_ch14_win1-step0p2_seed811",
      "dance_exe": "20261001_114452_dance_exe_ch14_win1-step0p2_seed811"
    },
    "711": {
      "walk_fix": "20260930_145658_walk_fix_ch14_win1-step1_seed711",
      "dance_fix": "20260930_145706_dance_fix_ch14_win1-step1_seed711",
      "walk_ins": "20261001_114529_walk_ins_ch14_win1-step0p2_seed711",
      "dance_ins": "20261001_114536_dance_ins_ch14_win1-step0p2_seed711",
      "walk_exe": "20261001_114545_walk_exe_ch14_win1-step0p2_seed711",
      "dance_exe": "20261001_114551_dance_exe_ch14_win1-step0p2_seed711"
    },
    "611": {
      "walk_fix": "20260930_145843_walk_fix_ch14_win1-step1_seed611",
      "dance_fix": "20260930_145850_dance_fix_ch14_win1-step1_seed611",
      "walk_ins": "20261001_114613_walk_ins_ch14_win1-step0p2_seed611",
      "dance_ins": "20261001_114618_dance_ins_ch14_win1-step0p2_seed611",
      "walk_exe": "20261001_114625_walk_exe_ch14_win1-step0p2_seed611",
      "dance_exe": "20261001_114632_dance_exe_ch14_win1-step0p2_seed611"
    },
    "511": {
      "walk_fix": "20260930_150026_walk_fix_ch14_win1-step1_seed511",
      "dance_fix": "20260930_150030_dance_fix_ch14_win1-step1_seed511",
      "walk_ins": "20261001_114701_walk_ins_ch14_win1-step0p2_seed511",
      "dance_ins": "20261001_114707_dance_ins_ch14_win1-step0p2_seed511",
      "walk_exe": "20261001_114713_walk_exe_ch14_win1-step0p2_seed511",
      "dance_exe": "20261001_114719_dance_exe_ch14_win1-step0p2_seed511"
    }
  }
}'''),
    "balanced": json.loads(r'''{
  "analysis_name": "Balanced EEGMiner decision fusion with 1.0 s windows and 0.2 s stride",
  "models": [
    "EEGMiner"
  ],
  "prediction_workbook_template": "{model_name}/test/{model_name}_test_predictions.xlsx",
  "prediction_sheet": "Subject_Predictions",
  "probability_threshold": 0.5,
  "probability_sum_tolerance": 0.00001,
  "expected_subject_count": 34,
  "expected_fold_ids": ["m001", "m002", "m003", "m004", "m005"],
  "seeds": [511, 611, 711, 811, 911],
  "components": [
    "walk_fix",
    "dance_fix",
    "walk_ins",
    "dance_ins",
    "walk_exe",
    "dance_exe"
  ],
  "component_input_roots": {
    "walk_fix": "fixation",
    "dance_fix": "fixation",
    "walk_ins": "temporal",
    "dance_ins": "temporal",
    "walk_exe": "temporal",
    "dance_exe": "temporal"
  },
  "component_run_name_tokens": {
    "walk_fix": "win1-step1",
    "dance_fix": "win1-step1",
    "walk_ins": "win1-step0p2",
    "dance_ins": "win1-step0p2",
    "walk_exe": "win1-step0p2",
    "dance_exe": "win1-step0p2"
  },
  "fusion_combinations": {
    "fix_both_tasks": ["walk_fix", "dance_fix"],
    "ins_both_tasks": ["walk_ins", "dance_ins"],
    "exe_both_tasks": ["walk_exe", "dance_exe"],
    "fix_and_ins_both_tasks": [
      "walk_fix",
      "dance_fix",
      "walk_ins",
      "dance_ins"
    ],
    "walk_all_phases": ["walk_fix", "walk_ins", "walk_exe"],
    "dance_all_phases": ["dance_fix", "dance_ins", "dance_exe"],
    "all_tasks": [
      "walk_fix",
      "dance_fix",
      "walk_ins",
      "dance_ins",
      "walk_exe",
      "dance_exe"
    ]
  },
  "run_manifest": {
    "911": {
      "walk_fix": "20260917_215411_walk_fix_ch14_win1-step1_seed911",
      "dance_fix": "20260917_221227_dance_fix_ch14_win1-step1_seed911",
      "walk_ins": "20261201_155911_walk_ins_ch14_win1-step0p2_seed911",
      "dance_ins": "20261201_155911_dance_ins_ch14_win1-step0p2_seed911",
      "walk_exe": "20261201_155911_walk_exe_ch14_win1-step0p2_seed911",
      "dance_exe": "20261201_155911_dance_exe_ch14_win1-step0p2_seed911"
    },
    "811": {
      "walk_fix": "20260930_145521_walk_fix_ch14_win1-step1_seed811",
      "dance_fix": "20260930_145530_dance_fix_ch14_win1-step1_seed811",
      "walk_ins": "20261201_155915_walk_ins_ch14_win1-step0p2_seed811",
      "dance_ins": "20261201_155915_dance_ins_ch14_win1-step0p2_seed811",
      "walk_exe": "20261201_155915_walk_exe_ch14_win1-step0p2_seed811",
      "dance_exe": "20261201_155915_dance_exe_ch14_win1-step0p2_seed811"
    },
    "711": {
      "walk_fix": "20260930_145658_walk_fix_ch14_win1-step1_seed711",
      "dance_fix": "20260930_145706_dance_fix_ch14_win1-step1_seed711",
      "walk_ins": "20261201_155919_walk_ins_ch14_win1-step0p2_seed711",
      "dance_ins": "20261201_155919_dance_ins_ch14_win1-step0p2_seed711",
      "walk_exe": "20261201_155919_walk_exe_ch14_win1-step0p2_seed711",
      "dance_exe": "20261201_155919_dance_exe_ch14_win1-step0p2_seed711"
    },
    "611": {
      "walk_fix": "20260930_145843_walk_fix_ch14_win1-step1_seed611",
      "dance_fix": "20260930_145850_dance_fix_ch14_win1-step1_seed611",
      "walk_ins": "20261201_155926_walk_ins_ch14_win1-step0p2_seed611",
      "dance_ins": "20261201_155926_dance_ins_ch14_win1-step0p2_seed611",
      "walk_exe": "20261201_155926_walk_exe_ch14_win1-step0p2_seed611",
      "dance_exe": "20261201_155926_dance_exe_ch14_win1-step0p2_seed611"
    },
    "511": {
      "walk_fix": "20260930_150026_walk_fix_ch14_win1-step1_seed511",
      "dance_fix": "20260930_150030_dance_fix_ch14_win1-step1_seed511",
      "walk_ins": "20261201_155930_walk_ins_ch14_win1-step0p2_seed511",
      "dance_ins": "20261201_155930_dance_ins_ch14_win1-step0p2_seed511",
      "walk_exe": "20261201_155930_walk_exe_ch14_win1-step0p2_seed511",
      "dance_exe": "20261201_155930_dance_exe_ch14_win1-step0p2_seed511"
    }
  }
}'''),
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fuse aligned subject-level probabilities from separately trained "
            "single-task models."
        )
    )
    parser.add_argument(
        "--configuration",
        choices=sorted(EMBEDDED_CONFIGS),
        default=ACTIVE_CONFIGURATION,
        help=(
            "Embedded configuration to run. Defaults to ACTIVE_CONFIGURATION "
            "in the user-configuration section."
        ),
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        help=(
            "Directory containing all selected single-task run folders. Use "
            "this for a one-root config, or use --input-root-map for configs "
            "whose components come from multiple roots."
        ),
    )
    parser.add_argument(
        "--input-root-map",
        action="append",
        default=[],
        metavar="ALIAS=PATH",
        help=(
            "Map a config root alias to a directory. May be supplied more than "
            "once, for example fixation=... and temporal=...."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Optional output override. By default, OUTPUT_DIRS in the "
            "user-configuration section is used."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Optional external configuration override. The normal workflow "
            "uses the manifests embedded in this Python file."
        ),
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        default=VALIDATE_ONLY,
        help="Validate all inputs and stop before calculating fusion results.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        help="Model names to process. Defaults to the models listed in the config.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        help="Random seeds to process. Defaults to the seeds listed in the config.",
    )
    parser.add_argument(
        "--combinations",
        nargs="+",
        help=(
            "Names of predefined fusion combinations to process. Defaults to all "
            "combinations in the config."
        ),
    )
    parser.add_argument(
        "--custom-fusion",
        action="append",
        default=[],
        metavar="NAME=SETTING1,SETTING2",
        help=(
            "Define or replace a fusion combination from the command line. "
            "This option may be supplied more than once."
        ),
    )
    return parser.parse_args()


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

    f2_denominator = 4 * asd_precision + sensitivity
    asd_f2 = (
        5 * asd_precision * sensitivity / f2_denominator
        if f2_denominator and not math.isnan(f2_denominator)
        else float("nan")
    )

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


def parse_custom_fusions(values: list[str]) -> dict[str, list[str]]:
    custom: dict[str, list[str]] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(
                f"Invalid --custom-fusion value {value!r}; expected NAME=SETTING1,SETTING2."
            )
        name, raw_members = value.split("=", 1)
        name = name.strip()
        members = [member.strip() for member in raw_members.split(",") if member.strip()]
        if not name or not members:
            raise ValueError(
                f"Invalid --custom-fusion value {value!r}; name and members are required."
            )
        custom[name] = members
    return custom


def resolve_input_roots(
    config: dict[str, Any], args: argparse.Namespace
) -> tuple[dict[str, Path], dict[str, str]]:
    """Resolve component-to-root mappings while preserving one-root configs."""
    root_map: dict[str, Path] = {}
    for value in args.input_root_map:
        if "=" not in value:
            raise ValueError(
                f"Invalid --input-root-map value {value!r}; expected ALIAS=PATH."
            )
        alias, raw_path = value.split("=", 1)
        alias = alias.strip()
        raw_path = raw_path.strip()
        if not alias or not raw_path:
            raise ValueError(
                f"Invalid --input-root-map value {value!r}; alias and path are required."
            )
        if alias in root_map:
            raise ValueError(f"Duplicate input-root alias: {alias}")
        root_map[alias] = Path(raw_path).resolve()

    component_roots = config.get("component_input_roots")
    if component_roots is None:
        if args.input_root is None:
            raise ValueError(
                "This config uses one input root; provide --input-root."
            )
        root_map["default"] = args.input_root.resolve()
        component_roots = {
            component: "default" for component in config["components"]
        }
    else:
        if args.input_root is not None:
            raise ValueError(
                "This config defines component_input_roots; use --input-root-map "
                "instead of --input-root."
            )
        missing_components = set(config["components"]) - set(component_roots)
        extra_components = set(component_roots) - set(config["components"])
        if missing_components or extra_components:
            raise ValueError(
                "component_input_roots must match components exactly; "
                f"missing={sorted(missing_components)}, extra={sorted(extra_components)}."
            )
        missing_aliases = set(component_roots.values()) - set(root_map)
        if missing_aliases:
            raise ValueError(
                f"Missing --input-root-map values for aliases: {sorted(missing_aliases)}"
            )

    for alias, root in root_map.items():
        if not root.is_dir():
            raise FileNotFoundError(f"Input root {alias!r} not found: {root}")
    return root_map, dict(component_roots)


def resolve_selection(
    config: dict[str, Any], args: argparse.Namespace
) -> tuple[list[str], list[int], dict[str, list[str]]]:
    models = list(args.models) if args.models else list(config["models"])
    seeds = list(args.seeds) if args.seeds else [int(seed) for seed in config["seeds"]]

    configured_combinations = {
        name: list(members)
        for name, members in config["fusion_combinations"].items()
    }
    custom_combinations = parse_custom_fusions(args.custom_fusion)
    configured_combinations.update(custom_combinations)

    if args.combinations:
        missing = set(args.combinations) - set(configured_combinations)
        if missing:
            raise ValueError(f"Unknown fusion combinations: {sorted(missing)}")
        combinations = {
            name: configured_combinations[name] for name in args.combinations
        }
    else:
        combinations = configured_combinations

    return models, seeds, combinations


def validate_config(
    config: dict[str, Any],
    models: list[str],
    seeds: list[int],
    combinations: dict[str, list[str]],
) -> None:
    if not models or any(not model.strip() for model in models):
        raise ValueError("At least one non-empty model name is required.")
    if len(models) != len(set(models)):
        raise ValueError("Duplicate model names were selected.")
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Seeds must be non-empty and unique.")

    seed_keys = [str(seed) for seed in seeds]
    components = set(config["components"])
    manifest = config["run_manifest"]

    missing_seeds = set(seed_keys) - set(manifest)
    if missing_seeds:
        raise ValueError(f"Selected seeds are missing from run_manifest: {sorted(missing_seeds)}")

    required_components = {
        component for members in combinations.values() for component in members
    }
    for seed in seed_keys:
        missing_components = required_components - set(manifest[seed])
        if missing_components:
            raise ValueError(
                f"Manifest for seed {seed} is missing components: {sorted(missing_components)}"
            )

    for name, members in combinations.items():
        unknown = set(members) - components
        if unknown:
            raise ValueError(f"Fusion combination {name} contains unknown components: {unknown}")
        if not members:
            raise ValueError(f"Fusion combination {name} is empty.")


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


def validate_alignment(
    loaded: dict[tuple[str, int, str], pd.DataFrame],
    models: list[str],
    seeds: list[int],
    components: list[str],
) -> None:
    reference = loaded[(models[0], seeds[0], components[0])][
        ["subject_id", "true_label"]
    ]
    reference_subjects = reference["subject_id"].tolist()
    reference_labels = reference.set_index("subject_id")["true_label"].to_dict()

    for model_name in models:
        for seed in seeds:
            for component in components:
                frame = loaded[(model_name, seed, component)]
                if frame["subject_id"].tolist() != reference_subjects:
                    raise ValueError(
                        "Subject identifiers do not align for "
                        f"model={model_name}, seed={seed}, component={component}."
                    )
                labels = frame.set_index("subject_id")["true_label"].to_dict()
                if labels != reference_labels:
                    raise ValueError(
                        "True labels do not align for "
                        f"model={model_name}, seed={seed}, component={component}."
                    )


def load_all_predictions(
    input_roots: dict[str, Path],
    component_roots: dict[str, str],
    config: dict[str, Any],
    models: list[str],
    seeds: list[int],
    components: list[str],
) -> tuple[dict[tuple[str, int, str], pd.DataFrame], list[dict[str, Any]]]:
    loaded: dict[tuple[str, int, str], pd.DataFrame] = {}
    validation_rows: list[dict[str, Any]] = []

    expected_fold_ids = set(config["expected_fold_ids"])
    for seed in seeds:
        seed_manifest = config["run_manifest"][str(seed)]
        for model_name in models:
            for component in components:
                run_name = seed_manifest[component]
                root_alias = component_roots[component]
                input_root = input_roots[root_alias]
                run_directory = input_root / run_name
                if not run_directory.is_dir():
                    raise FileNotFoundError(f"Run directory not found: {run_directory}")
                if run_directory.name != run_name:
                    raise ValueError(f"Run directory does not match manifest: {run_directory}")

                expected_token = (
                    config.get("component_run_name_tokens", {}).get(component)
                )
                if expected_token and expected_token not in run_directory.name:
                    raise ValueError(
                        f"Run for {component} does not contain expected temporal-setting "
                        f"token {expected_token!r}: {run_directory.name}"
                    )

                relative_workbook = config["prediction_workbook_template"].format(
                    model_name=model_name
                )
                workbook = run_directory / relative_workbook
                frame = read_and_validate_prediction(
                    workbook=workbook,
                    sheet_name=config["prediction_sheet"],
                    expected_subject_count=int(config["expected_subject_count"]),
                    expected_fold_ids=expected_fold_ids,
                    probability_tolerance=float(config["probability_sum_tolerance"]),
                )
                loaded[(model_name, int(seed), component)] = frame
                validation_rows.append(
                    {
                        "model_name": model_name,
                        "seed": int(seed),
                        "component": component,
                        "input_root_alias": root_alias,
                        "input_root": str(input_root),
                        "run_name": run_name,
                        "workbook": str(workbook),
                        "subject_count": int(frame["subject_id"].nunique()),
                        "fold_ids": sorted(frame["model_id"].astype(str).unique()),
                        "status": "valid",
                    }
                )

    validate_alignment(
        loaded=loaded,
        models=models,
        seeds=seeds,
        components=components,
    )
    return loaded, validation_rows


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
                    base["fused_ASD_probability"] >= threshold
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


def main() -> None:
    args = parse_args()
    if args.config is None:
        config = EMBEDDED_CONFIGS[args.configuration]
        config_report_path = Path(__file__).resolve()
    else:
        config = load_config(args.config)
        config_report_path = args.config

    if not args.input_root_map:
        temporal_root = (
            BALANCED_TEMPORAL_INPUT_ROOT
            if args.configuration == "balanced"
            else IMBALANCED_TEMPORAL_INPUT_ROOT
        )
        args.input_root_map = [
            f"fixation={FIXATION_INPUT_ROOT}",
            f"temporal={temporal_root}",
        ]
    if args.output_dir is None:
        args.output_dir = OUTPUT_DIRS[args.configuration]

    models, seeds, combinations = resolve_selection(config, args)
    validate_config(config, models, seeds, combinations)
    required_components = sorted(
        {component for members in combinations.values() for component in members}
    )

    input_roots, component_roots = resolve_input_roots(config, args)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    loaded, validation_rows = load_all_predictions(
        input_roots=input_roots,
        component_roots=component_roots,
        config=config,
        models=models,
        seeds=seeds,
        components=required_components,
    )
    write_validation_report(
        output_path=output_dir / "validation_report.json",
        config_path=config_report_path,
        analysis_name=config.get("analysis_name", "selected single-task models"),
        input_roots=input_roots,
        component_roots=component_roots,
        validation_rows=validation_rows,
    )

    if args.validate_only:
        print(
            f"Validation completed: {len(validation_rows)} runs are valid. "
            "No fusion results were generated."
        )
        return

    predictions, seed_metrics, summary = perform_fusion(
        loaded=loaded,
        config=config,
        models=models,
        seeds=seeds,
        combinations=combinations,
    )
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
