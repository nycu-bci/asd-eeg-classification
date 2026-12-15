"""Run cross-task testing for multiple comparison folders and models."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from test.run_cross_task_test import run_cross_task_test


# ---------------------------------------------------------------------------
# User configuration
# ---------------------------------------------------------------------------

# Option 1: list selected initialized cross-task run folders explicitly.
# When this list is non-empty, SCAN_ROOT is ignored.
RUN_ROOTS = [
    # Path(
    #     "/mnt/home/2024/poshiang/ASD_v1/output/"
    #     "cross_task_generalization/CHANGE_ME"
    # ),
]

# Option 2: when RUN_ROOTS is empty, recursively scan this folder for
# cross-task config/pipeline_config.json files.
SCAN_ROOT = Path(
    "/mnt/home/2024/poshiang/ASD_v1/output/cross_task_generalization_1_0p2_blanced"
)

# Run only the models listed here.  Add or remove names as needed.
MODEL_NAMES = [
    # "EEGMiner",
    'AttentionBaseNet',
    # 'Conformer',
    # 'CTNet',
    # 'EEGITNet',
    # 'EEGNet',
    # 'EEGNeX',
    # 'EEGTCNet',
    # 'FBCNet',
    # 'FBLightConvNet',
    # 'MBSzEEGNet',
    # 'MSVTNet',
    # 'Oh_CNN',
    # 'SCCNet',
    # 'ShallowConvNet',
]

RUN_TSNE = False
SKIP_COMPLETED = True
STOP_ON_ERROR = True


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------

def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def is_cross_task_run(run_root):
    pipeline_config_path = Path(run_root) / "config" / "pipeline_config.json"
    if not pipeline_config_path.is_file():
        return False
    pipeline_config = load_json(pipeline_config_path)
    return (
        pipeline_config.get("run", {}).get("experiment_type")
        == "cross_task_generalization"
    )


def discover_run_roots(scan_root):
    scan_root = Path(scan_root).expanduser().resolve()
    if not scan_root.exists():
        raise FileNotFoundError(f"Scan root does not exist: {scan_root}")
    if not scan_root.is_dir():
        raise ValueError(f"Scan root is not a directory: {scan_root}")

    run_roots = []
    seen = set()
    for pipeline_config_path in sorted(
        scan_root.rglob("config/pipeline_config.json"),
        key=lambda path: str(path),
    ):
        run_root = pipeline_config_path.parent.parent.resolve()
        if run_root in seen or not is_cross_task_run(run_root):
            continue
        seen.add(run_root)
        run_roots.append(run_root)
    return run_roots


def get_selected_run_roots():
    if RUN_ROOTS:
        selected = []
        seen = set()
        for run_root in RUN_ROOTS:
            resolved = Path(run_root).expanduser().resolve()
            if resolved in seen:
                continue
            if not is_cross_task_run(resolved):
                raise ValueError(
                    "Selected folder is not an initialized cross-task run: "
                    f"{resolved}"
                )
            seen.add(resolved)
            selected.append(resolved)
        return selected
    return discover_run_roots(SCAN_ROOT)


def get_overall_metrics_path(run_root, model_name):
    return (
        Path(run_root)
        / model_name
        / "test"
        / f"{model_name}_test_metrics.xlsx"
    )


def main():
    if not MODEL_NAMES:
        raise ValueError("MODEL_NAMES is empty. Select at least one model.")

    run_roots = get_selected_run_roots()
    if not run_roots:
        raise ValueError(
            "No initialized cross-task run folders were selected or found."
        )

    print("========== CROSS-TASK TEST EXECUTION PLAN ==========")
    print(f"Run roots: {len(run_roots)}")
    print(f"Models: {MODEL_NAMES}")
    print(f"Total run-model combinations: {len(run_roots) * len(MODEL_NAMES)}")
    print(f"Run t-SNE: {RUN_TSNE}")
    print(f"Skip completed: {SKIP_COMPLETED}")

    completed = []
    skipped = []
    errors = []

    for run_root in run_roots:
        for model_name in MODEL_NAMES:
            metrics_path = get_overall_metrics_path(run_root, model_name)
            if SKIP_COMPLETED and metrics_path.is_file():
                print(
                    "\nSKIP completed: "
                    f"run_root={run_root} | model={model_name}"
                )
                skipped.append(
                    {
                        "run_root": str(run_root),
                        "model_name": model_name,
                        "metrics_path": str(metrics_path),
                    }
                )
                continue

            print(f"\n========== RUN: {run_root}")
            print(f"========== MODEL: {model_name}")
            try:
                result = run_cross_task_test(
                    run_root=run_root,
                    model_name=model_name,
                    run_tsne=RUN_TSNE,
                )
                completed.append(
                    {
                        "run_root": str(run_root),
                        "model_name": model_name,
                        "test_root": str(result["test_root"]),
                        "source_task_group": result["source_task_group"],
                        "target_task_group": result["target_task_group"],
                    }
                )
            except Exception as error:
                error_row = {
                    "run_root": str(run_root),
                    "model_name": model_name,
                    "error": repr(error),
                }
                errors.append(error_row)
                print(
                    f"ERROR: run_root={run_root}, "
                    f"model={model_name}: {error}"
                )
                if STOP_ON_ERROR:
                    raise

    print("\n========== CROSS-TASK TEST SUMMARY ==========")
    print(f"Completed: {len(completed)}")
    print(f"Skipped: {len(skipped)}")
    print(f"Failed: {len(errors)}")

    if errors:
        print("\nFailures:")
        for error in errors:
            print(
                f" - {error['run_root']} | {error['model_name']} | "
                f"{error['error']}"
            )
    else:
        print("\nAll selected cross-task tests are complete.")

    return {
        "run_roots": run_roots,
        "completed": completed,
        "skipped": skipped,
        "errors": errors,
    }


if __name__ == "__main__":
    main()
