# ASD EEG Classification

This repository contains the Move4AS EEG classification workflow for within-task classification, cross-task testing, multi-task data pooling and decision fusion. The dataset and experimental outputs are stored separately.

## Installation

From the repository root, create and activate the environment:

```bash
conda env create -f environment.yml
conda activate asd-eeg-handover
```

Alternatively, install `requirements.txt` with `python -m pip install -r requirements.txt` in a Python 3.9 environment. Use a compatible PyTorch installation for the target GPU and CUDA runtime.

## Training and testing

1. In `initializer/run_initializer.py`, set `RESULTS_ROOT`, `TASK_GROUP`, dataset paths, window settings and the seed. Run `python -m initializer.run_initializer`.
2. In `pipeline/run_pipeline.py`, set `RUN_ROOTS` to the initialized run directories and select `MODEL_NAMES`. Run `python -m pipeline.run_pipeline`. For directory discovery, configure `SCAN_ROOT` in `pipeline/run_all_pipelines_under_directory.py` and run it as a module.
3. To evaluate existing checkpoints only, set the run path and model in `test/run_test.py` and run `python -m test.run_test`.

The scripts contain paths from the original server. Replace active paths with local dataset and run locations before executing them. The two pipeline entry points enable `OVERWRITE_MODEL_CONFIG` by default. Set it to `False` when reusing a run's saved model configuration so its learning rate and batch size are preserved. Preserve the corresponding dataset, split and checkpoints when reproducing an existing result.

For cross-task evaluation, configure `initializer/run_cross_task_generalization_batch.py` with the source runs and target contexts, then configure `pipeline/run_all_cross_task_tests.py` to point at the initialized comparisons. Use the matching source checkpoints for testing.

## Data pooling and decision fusion

The test workflow writes `Subject_Predictions` and `Subject_Equal_Context`. For pooled models, use `Subject_Equal_Context` and its associated metrics for equal-context evaluation. It averages windows within each trial, trials within each task context, then task-context probabilities with equal weights per participant.

For decision fusion, set `INPUT_ROOT`, `OUTPUT_ROOT` and `SAMPLING_CONDITION` in `decision_fusion/run_decision_fusion.py`. The input must contain completed single-task runs with `config/pipeline_config.json` and `<model>/test/<model>_test_predictions.xlsx`. The script reads `Subject_Predictions` and averages the available constituent task predictions with equal weights for each complete combination. ASD is assigned when the fused ASD probability is greater than 0.5.

```bash
python decision_fusion/run_decision_fusion.py
```

The `analysis/` directory contains scripts for comparing model and cross-task results across seeds.
