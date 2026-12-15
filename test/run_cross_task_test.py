"""Run one model for one initialized cross-task comparison.

The target run supplies the target dataset and output location.  Model
configuration and trained checkpoints are loaded from the source run recorded
in ``config/pipeline_config.json``.
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from test.test_model import Test


RUN_ROOT = Path("results/CHANGE_ME")
MODEL_NAME = "EEGMiner"
RUN_TSNE = False


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def validate_cross_task_config(pipeline_config, pipeline_config_path):
    experiment_type = pipeline_config.get("run", {}).get("experiment_type")
    if experiment_type != "cross_task_generalization":
        raise ValueError(
            "The selected run is not a cross-task generalization run: "
            f"{pipeline_config_path}"
        )

    task_config = pipeline_config.get("task", {})
    source_task_group = task_config.get("source_task_group")
    target_task_group = task_config.get("target_task_group")
    if not source_task_group or not target_task_group:
        raise ValueError(
            "Cross-task config must contain task.source_task_group and "
            "task.target_task_group."
        )

    source_run_root = pipeline_config.get("source", {}).get("run_root")
    if not source_run_root:
        raise ValueError("Cross-task config must contain source.run_root.")

    if "split_plan" not in pipeline_config:
        raise ValueError("Cross-task config does not contain split_plan.")
    if "dataset" not in pipeline_config:
        raise ValueError("Cross-task config does not contain dataset.")
    if "training" not in pipeline_config:
        raise ValueError("Cross-task config does not contain training.")


def run_cross_task_test(run_root, model_name, run_tsne=False):
    run_root = Path(run_root).expanduser().resolve()
    pipeline_config_path = run_root / "config" / "pipeline_config.json"
    if not pipeline_config_path.is_file():
        raise FileNotFoundError(
            f"Pipeline config not found: {pipeline_config_path}"
        )

    pipeline_config = load_json(pipeline_config_path)
    validate_cross_task_config(pipeline_config, pipeline_config_path)

    source_run_root = Path(
        pipeline_config["source"]["run_root"]
    ).expanduser().resolve()
    source_model_root = source_run_root / model_name
    source_model_config_path = (
        source_model_root / "config" / "model_config.json"
    )
    if not source_model_config_path.is_file():
        raise FileNotFoundError(
            f"Source model config not found: {source_model_config_path}"
        )

    source_model_config = load_json(source_model_config_path)
    if source_model_config.get("fixed_params") is None:
        raise ValueError(
            f"{model_name} fixed_params is null in {source_model_config_path}. "
            "The source model must complete pilot/full training before "
            "cross-task testing."
        )

    configured_model_name = source_model_config.get("model_name")
    if configured_model_name != model_name:
        raise ValueError(
            "Source model-name mismatch: "
            f"requested '{model_name}', but source config contains "
            f"'{configured_model_name}'."
        )

    for model_id in pipeline_config["split_plan"]:
        model_path = (
            source_model_root
            / "full"
            / model_id
            / f"{model_name}_{model_id}_best_model.pth"
        )
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Source full-model weight not found: {model_path}"
            )

    output_model_root = run_root / model_name
    dataset_config = pipeline_config["dataset"]
    training_config = pipeline_config["training"]
    target_task_group = pipeline_config["task"]["target_task_group"]

    tester = Test(
        model_root=output_model_root,
        checkpoint_model_root=source_model_root,
        model_name=configured_model_name,
        split_plan=pipeline_config["split_plan"],
        fixed_params=source_model_config["fixed_params"],
        dataset_paths=dataset_config["dataset_paths"],
        task_group=target_task_group,
        full_channels=dataset_config["full_channels"],
        selected_channels=dataset_config["selected_channels"],
        full_bands=dataset_config["full_bands"],
        selected_bands=dataset_config["selected_bands"],
        window_sec=dataset_config["window_sec"],
        step_sec=dataset_config["step_sec"],
        sfreq=dataset_config["sfreq"],
        seed=training_config["seed"],
        run_permutation_test=training_config.get(
            "run_permutation_test", False
        ),
        run_tsne=run_tsne,
    )
    tester.load_dataset()
    tester.test()

    return {
        "run_root": run_root,
        "source_run_root": source_run_root,
        "source_model_root": source_model_root,
        "output_model_root": output_model_root,
        "pipeline_config_path": pipeline_config_path,
        "source_model_config_path": source_model_config_path,
        "test_root": output_model_root / "test",
        "source_task_group": pipeline_config["task"][
            "source_task_group"
        ],
        "target_task_group": target_task_group,
    }


def main():
    result = run_cross_task_test(
        run_root=RUN_ROOT,
        model_name=MODEL_NAME,
        run_tsne=RUN_TSNE,
    )
    print(
        "Cross-task test complete: "
        f"{result['source_task_group']} -> {result['target_task_group']} | "
        f"{result['test_root']}"
    )


if __name__ == "__main__":
    main()
