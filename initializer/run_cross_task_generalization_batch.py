"""Initialize cross-task generalization evaluation folders.

Each entry in ``RUN_CONFIGS`` creates one independent directed comparison:

    source_task_group -> target_task_group

The trained checkpoints remain in ``source_run_root``.  The newly initialized
folder stores the target-task configuration and, later, the cross-task test
outputs.  This script does not retrain or copy the source models.
"""
import sys
import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import SUBJECTS, TASK_GROUPS
from initializer.run_initializer import DATASET_CONFIG, initialize_run, write_json


# ---------------------------------------------------------------------------
# User configuration
# ---------------------------------------------------------------------------

RESULTS_ROOT = Path(
    "/mnt/home/2024/poshiang/ASD_handover/output/cross_task_results/911"
)

# Enter the six trained 1.0 s-window source run folders for one seed.  The
# source stride may differ from the target stride because it does not change
# the model input shape.  The initializer deliberately does not search for or
# guess these paths.
# Replace every ``None`` before running the script.  Run the initializer once
# per seed after replacing these six paths.
SOURCE_RUN_ROOTS = {
    "walk_fix": "/mnt/home/2024/poshiang/ASD_handover/output/single_task_sliding_1_0p2/911/20261228_200607_walk_fix_ch14_win1-step0p2_seed911",
    "walk_ins": "/mnt/home/2024/poshiang/ASD_handover/output/single_task_sliding_1_0p2/911/20261228_200607_walk_ins_ch14_win1-step0p2_seed911",
    "walk_exe": "/mnt/home/2024/poshiang/ASD_handover/output/single_task_sliding_1_0p2/911/20261228_200607_walk_exe_ch14_win1-step0p2_seed911",
    "dance_fix": "/mnt/home/2024/poshiang/ASD_handover/output/single_task_sliding_1_0p2/911/20261228_200607_dance_fix_ch14_win1-step0p2_seed911",
    "dance_ins": "/mnt/home/2024/poshiang/ASD_handover/output/single_task_sliding_1_0p2/911/20261228_200607_dance_ins_ch14_win1-step0p2_seed911",
    "dance_exe": "/mnt/home/2024/poshiang/ASD_handover/output/single_task_sliding_1_0p2/911/20261228_200607_dance_exe_ch14_win1-step0p2_seed911",
}

CROSS_TASK_GROUPS = [
    "walk_fix",
    "walk_ins",
    "walk_exe",
    "dance_fix",
    "dance_ins",
    "dance_exe",
]

# Generate all 15 task pairs in both directions: 6 * 5 = 30 independent
# source -> target comparison folders.  Same-task diagonal comparisons are not
# included because they are already available from the source runs.
RUN_CONFIGS = [
    {
        "source_task_group": source_task_group,
        "target_task_group": target_task_group,
        "source_run_root": SOURCE_RUN_ROOTS[source_task_group],
    }
    for source_task_group in CROSS_TASK_GROUPS
    for target_task_group in CROSS_TASK_GROUPS
    if source_task_group != target_task_group
]

WINDOW_SEC = 1.0
STEP_SEC = 0.2
STOP_ON_ERROR = True
RUN_NAME_PREFIX = "cross-task"


# ---------------------------------------------------------------------------
# Initializer implementation
# ---------------------------------------------------------------------------

def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_source_pipeline_config(source_run_root):
    if source_run_root is None:
        raise ValueError(
            "source_run_root is not configured. Fill every path in "
            "SOURCE_RUN_ROOTS before running the initializer."
        )
    source_run_root = Path(source_run_root).expanduser().resolve()
    pipeline_config_path = source_run_root / "config" / "pipeline_config.json"
    if not pipeline_config_path.is_file():
        raise FileNotFoundError(
            f"Source pipeline config not found: {pipeline_config_path}"
        )
    return source_run_root, pipeline_config_path, load_json(pipeline_config_path)


def validate_task_group(task_group, field_name):
    if task_group not in TASK_GROUPS:
        valid = ", ".join(sorted(TASK_GROUPS))
        raise ValueError(
            f"Unknown {field_name} '{task_group}'. Valid task groups: {valid}"
        )


def validate_source_config(source_task_group, source_config):
    source_task = source_config.get("task", {}).get("task_group")
    if source_task != source_task_group:
        raise ValueError(
            "Source task mismatch: "
            f"RUN_CONFIGS specifies '{source_task_group}', but the source "
            f"pipeline config contains '{source_task}'."
        )

    source_dataset = source_config.get("dataset", {})
    source_window_sec = float(source_dataset.get("window_sec", -1))
    if source_window_sec != WINDOW_SEC:
        raise ValueError(
            "The source run must use the common cross-task input length: "
            f"window_sec={WINDOW_SEC:g}. "
            f"Found window_sec={source_window_sec:g}."
        )

    if "split_plan" not in source_config:
        raise ValueError("The source pipeline config does not contain split_plan.")
    if "training" not in source_config:
        raise ValueError("The source pipeline config does not contain training.")

def build_target_dataset_config():
    dataset_config = deepcopy(DATASET_CONFIG)
    dataset_config["window_sec"] = WINDOW_SEC
    dataset_config["step_sec"] = STEP_SEC
    return dataset_config


def build_run_name(
    source_task_group,
    target_task_group,
    source_config,
    created_at,
):
    seed = source_config["training"]["seed"]
    selected_channels = source_config["dataset"]["selected_channels"]
    date_tag = created_at.strftime("%Y%m%d_%H%M%S")
    window_tag = (
        f"win{WINDOW_SEC:g}-step{STEP_SEC:g}".replace(".", "p")
    )
    return (
        f"{RUN_NAME_PREFIX}_{date_tag}_"
        f"train-{source_task_group}_test-{target_task_group}_"
        f"ch{len(selected_channels)}_{window_tag}_seed{seed}"
    )


def initialize_cross_task_run(run_config, created_at):
    source_task_group = run_config["source_task_group"]
    target_task_group = run_config["target_task_group"]
    validate_task_group(source_task_group, "source_task_group")
    validate_task_group(target_task_group, "target_task_group")

    source_run_root, source_pipeline_config_path, source_config = (
        get_source_pipeline_config(run_config["source_run_root"])
    )
    validate_source_config(source_task_group, source_config)

    run_name = run_config.get("run_name") or build_run_name(
        source_task_group=source_task_group,
        target_task_group=target_task_group,
        source_config=source_config,
        created_at=created_at,
    )

    # Reuse the source split plan and training metadata.  initialize_run filters
    # the dataset paths to the target task because this folder is evaluation-only.
    result = initialize_run(
        results_root=RESULTS_ROOT,
        task_group=target_task_group,
        dataset_config=build_target_dataset_config(),
        subjects=source_config.get("subjects", SUBJECTS),
        split_condition=source_config.get("split_condition", "ordered"),
        split_plan=source_config["split_plan"],
        training_config=deepcopy(source_config["training"]),
        run_name=run_name,
        created_at=created_at,
    )

    pipeline_config = result["pipeline_config"]
    pipeline_config["run"]["experiment_type"] = "cross_task_generalization"
    pipeline_config["task"]["source_task_group"] = source_task_group
    pipeline_config["task"]["target_task_group"] = target_task_group
    pipeline_config["source"] = {
        "run_root": str(source_run_root),
        "pipeline_config_path": str(source_pipeline_config_path),
        "window_sec": source_config["dataset"]["window_sec"],
        "step_sec": source_config["dataset"]["step_sec"],
    }
    pipeline_config["evaluation"] = {
        "prediction_level": "subject",
        "segment_aggregation": "mean_probability",
        "reuse_source_checkpoints": True,
    }
    write_json(result["pipeline_config_path"], pipeline_config)
    result["pipeline_config"] = pipeline_config
    return result


def main():
    if not RUN_CONFIGS:
        raise ValueError(
            "RUN_CONFIGS is empty. Add at least one source/target/source_run_root "
            "entry before running this initializer."
        )

    created_at = datetime.now().astimezone()
    results = []
    errors = []

    for run_config in RUN_CONFIGS:
        try:
            result = initialize_cross_task_run(run_config, created_at)
            results.append(result)
            print(f"Initialized cross-task run: {result['run_root']}")
            print(f"Pipeline config: {result['pipeline_config_path']}")
        except Exception as error:
            errors.append({"run_config": run_config, "error": repr(error)})
            print(f"ERROR: run_config={run_config}: {error}")
            if STOP_ON_ERROR:
                raise

    if errors:
        print("\nFinished with errors:")
        for error in errors:
            print(f" - {error['run_config']} | {error['error']}")
    else:
        print("\nAll selected cross-task runs are initialized.")

    if results:
        print("\nInitialized run roots:")
        for result in results:
            print(f" - {result['run_root']}")


if __name__ == "__main__":
    main()
