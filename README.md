# ASD EEG Classification Framework

This repository provides a deep-learning framework for task-dependent
EEG-based Autism Spectrum Disorder (ASD) classification using the Move4AS
dataset.

The framework supports:

- task-dependent ASD versus Control classification;
- cross-task generalization;
- multi-context data pooling and decision fusion;
- balanced and imbalanced training-window sampling;
- subject-level prediction aggregation;
- pilot hyperparameter selection, full training, and testing;
- multi-seed result aggregation and statistical analysis.

## Research Questions

1. **Task-Dependent Classification**  
   How does ASD classification performance vary across movement tasks and
   experimental phases?

2. **Cross-Task Generalization**  
   Does classification information learned in one task context generalize to
   another context?

3. **Information Integration**  
   How do data pooling and decision fusion integrate information from multiple
   task contexts?

## Task Contexts

The framework evaluates six task contexts:

- `walk_fix`
- `walk_ins`
- `walk_exe`
- `dance_fix`
- `dance_ins`
- `dance_exe`

The primary temporal input uses a 1.0-second window with a 0.2-second stride.

## Repository Structure

```text
ASD_v1/
├── analysis/       # Result aggregation, plotting, and statistical preparation
├── config/         # Subjects, tasks, task groups, and model search spaces
├── exp_sota/       # Additional EEG classification architectures
├── full/           # Full model training
├── initializer/    # Experiment and model initialization
├── ml/             # Machine-learning utilities
├── models/         # EEG deep-learning architectures
├── pilot/          # Pilot training and hyperparameter selection
├── pipeline/       # End-to-end and batch execution scripts
├── plots/          # Plotting utilities
├── test/           # Within-task and cross-task evaluation
├── test_xai/       # Explainability and XAI evaluation
├── utils/          # Dataset, sampling, split, seed, and training utilities
├── environment.yml
├── requirements.txt
└── setup.py
```

Generated datasets, model checkpoints, logs, and experiment outputs are not
included in this repository.

## Environment Setup

### Option 1: Conda environment

```bash
conda env create -f environment.yml
conda activate chen_adhd
pip install -e .
```

### Option 2: Existing Python environment

```bash
pip install -r requirements.txt
pip install -e .
```

Editable installation allows modules in this repository to be imported from
different working directories.

## Dataset Configuration

The dataset is not distributed with this repository.

Before running an experiment, update the dataset paths and experiment settings
in:

```text
initializer/run_initializer.py
```

The main settings include:

- `RESULTS_ROOT`
- `TASK_GROUP`
- `DATASET_CONFIG["dataset_paths"]`
- `window_sec`
- `step_sec`
- training seed
- pilot and full-training epochs
- sampling strategy

The default framework uses five subject-level splits. For each split:

- three folds are used for training;
- one fold is used for validation;
- one fold is used for testing.

All EEG data from the same participant remain in the same partition to prevent
subject leakage.

## Initialize an Experiment

After configuring `initializer/run_initializer.py`, run:

```bash
python -m initializer.run_initializer
```

This creates an experiment folder containing the pipeline configuration and
subject-level split plan.

## Run the Training and Evaluation Pipeline

Configure the following fields in:

```text
pipeline/run_pipeline.py
```

- `RUN_ROOTS`
- `MODEL_NAMES`
- pipeline-stage flags
- optional fixed hyperparameters

Then run:

```bash
python -m pipeline.run_pipeline
```

The pipeline can execute:

1. model initialization;
2. pilot hyperparameter selection;
3. full training;
4. test evaluation;
5. optional t-SNE generation.

## Hyperparameter Selection

Pilot training evaluates combinations of:

- learning rate;
- batch size.

The selected hyperparameters are stored in the model configuration and used
for full training. Test data are not used for hyperparameter selection.

## Prediction Aggregation

Model outputs are aggregated in two stages:

1. segment-level Softmax probabilities are averaged within each trial;
2. trial-level probabilities are averaged within each participant.

The class with the highest subject-level probability becomes the final
prediction.

The primary evaluation metrics are:

- Balanced Accuracy;
- ASD-class F2.

## Cross-Task Generalization

Configure the six trained source-run folders in:

```text
initializer/run_cross_task_generalization_batch.py
```

Then initialize the 30 directed source-to-target comparisons:

```bash
python -m initializer.run_cross_task_generalization_batch
```

Configure the target evaluation batch in:

```text
pipeline/run_all_cross_task_tests.py
```

Then run:

```bash
python -m pipeline.run_all_cross_task_tests
```

The source-trained model is evaluated directly on a different target context
without target-task retraining or fine-tuning.

## Training-Window Sampling Conditions

Two training conditions are supported:

- **Imbalanced:** retain all available training windows;
- **Balanced:** randomly select one window from each training trial.

Sampling is applied only to the training partition. Validation and testing
retain all available windows.

## Run Decision Fusion

[`decision_fusion/run_decision_fusion.py`](decision_fusion/run_decision_fusion.py)
is the self-contained entry point for combining participant-level
probabilities from separately trained single-task models. It does not retrain
models or modify source prediction workbooks.

### Configure Decision Fusion

Edit the **User configuration** section near the top of the Python file:

```python
ACTIVE_CONFIGURATION = "imbalanced"  # or "balanced"

FIXATION_INPUT_ROOT = Path("/path/to/single_task_non_sliding")
IMBALANCED_TEMPORAL_INPUT_ROOT = Path("/path/to/single_task_sliding_1_0p2")
BALANCED_TEMPORAL_INPUT_ROOT = Path("/path/to/single_task_sliding_1_0p2_balanced")

OUTPUT_DIRS = {
    "imbalanced": Path("/path/to/decision_fusion_imbalanced"),
    "balanced": Path("/path/to/decision_fusion_balanced"),
}
```

The balanced and imbalanced run manifests, five random seeds, model lists,
six task components, and seven fusion combinations are embedded in the same
file. No external JSON configuration is required.

Every run in the embedded manifest must contain:

```text
<run>/<model>/test/<model>_test_predictions.xlsx
```

The script reads the `Subject_Predictions` worksheet. Before fusion, it checks
the workbooks, required columns, participants, fold identifiers, probability
ranges, task alignment, true labels, seeds, and run-name tokens.

### Validate and Run

Set `VALIDATE_ONLY = True` and run:

```bash
python decision_fusion/run_decision_fusion.py
```

After validation succeeds, change `VALIDATE_ONLY` to `False` and run the same
command to generate the results.

For each model and seed, the script aligns participants across the selected
single-task settings and averages their ASD probabilities with equal weights.
The final label is ASD when the fused probability is at least 0.5. Metrics are
calculated separately for each seed and then summarized across seeds.

The seven predefined compositions are fixation across tasks, instruction
across tasks, execution across tasks, fixation and instruction across tasks,
walking across all phases, dancing across all phases, and all task-phase
settings.

The selected output directory receives:

- `validation_report.json`
- `subject_level_fusion_predictions.csv`
- `seed_level_fusion_metrics.csv`
- `fusion_metric_summary.csv`
- `decision_fusion_results.xlsx`
- `supplementary_decision_fusion_table.tex`

The normal workflow requires no arguments. Advanced users may temporarily
override the embedded selection:

```bash
python decision_fusion/run_decision_fusion.py \
  --configuration balanced \
  --models EEGMiner \
  --seeds 511 611 711 811 911 \
  --combinations fix_both_tasks all_tasks
```

### Reproduce the EEGMiner task-integration comparison

Run decision fusion for both sampling conditions and aggregate the matched
single-task and pooled runs across seeds. Prepare the seed-level comparison
from those outputs, then recompute pooled test predictions with equal task
context weights. Edit the **User configuration** paths near the top of each
script if your files use a different layout. The second script's
`ANOVA_INPUT` should point to the JSON written by the first script.

```bash
python data_pooling/prepare_task_integration_anova_data.py
python data_pooling/recalculate_equal_context_pooling.py
```

The analysis root contains `multi_seed/` and its single-task and multi-task
metric workbooks. The pooling root contains the raw
`multi_task_sliding_1_0p2_imbalanced/` and
`multi_task_sliding_1_0p2_balanced/` run folders, with prediction workbooks and
their matching `config/pipeline_config.json` files. The script averages saved
trial probabilities within context, then averages contexts equally for each
participant. It writes the aggregation audit, seed-level metrics, summary,
repeated-measures ANOVA, and Holm-adjusted paired comparisons as CSV.

## Output Structure

Each initialized run stores its configuration and model-specific outputs under
the selected results root.

A typical run contains:

```text
run_root/
├── config/
│   └── pipeline_config.json
└── MODEL_NAME/
    ├── config/
    ├── pilot/
    ├── full/
    └── test/
```

Large generated outputs and trained checkpoints should remain outside Git
version control.

## Reproducibility

Experiments use:

- fixed subject-level split plans;
- explicit random seeds;
- stored pipeline and model configuration files;
- separate training, validation, and testing partitions;
- repeated evaluation across five random seeds.

## Development Status

This repository is under active development. Paths and experiment selections
are currently configured through the Python initializer and batch-runner
scripts.

## Citation

Citation information will be added after publication.