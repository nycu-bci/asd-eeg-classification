import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import SUBJECTS
from initializer.run_initializer import (
    DATASET_CONFIG,
    N_SPLITS,
    RESULTS_ROOT,
    SPLIT_CONDITION,
    TRAINING_CONFIG,
    initialize_run,
)
from utils.split_plan import create_split_plan


RUN_CONFIGS = [
    # {'task_group': 'walk_fix', 'window_sec': 1.0, 'step_sec': 1.0},
    # {'task_group': 'dance_fix', 'window_sec': 1.0, 'step_sec': 1.0},
    # {'task_group': 'walk_ins', 'window_sec': 3.0, 'step_sec': 1.0},
    # {'task_group': 'dance_ins', 'window_sec': 3.0, 'step_sec': 1.0},
    # {'task_group': 'walk_exe', 'window_sec': 4.0, 'step_sec': 1.0},
    # {'task_group': 'dance_exe', 'window_sec': 4.0, 'step_sec': 1.0},
    
    {'task_group': 'walk_fix', 'window_sec': 1.0, 'step_sec': 0.2},
    {'task_group': 'dance_fix', 'window_sec': 1.0, 'step_sec': 0.2},
    # {'task_group': 'walk_ins', 'window_sec': 1.0, 'step_sec': 0.2},
    # {'task_group': 'dance_ins', 'window_sec': 1.0, 'step_sec': 0.2},
    # {'task_group': 'walk_exe', 'window_sec': 1.0, 'step_sec': 0.2},
    # {'task_group': 'dance_exe', 'window_sec': 1.0, 'step_sec': 0.2},
    
    # {'task_group': 'walk_all_phases', 'window_sec': 1.0, 'step_sec': 1.0},
    # {'task_group': 'dance_all_phases', 'window_sec': 1.0, 'step_sec': 1.0},
    # {'task_group': 'fix_both_tasks', 'window_sec': 1.0, 'step_sec': 1.0},
    # {'task_group': 'ins_both_tasks', 'window_sec': 1.0, 'step_sec': 1.0},
    # {'task_group': 'fix_and_ins_both_tasks', 'window_sec': 1.0, 'step_sec': 1.0},
    # {'task_group': 'exe_both_tasks', 'window_sec': 1.0, 'step_sec': 1.0},
    # {'task_group': 'all_tasks', 'window_sec': 1.0, 'step_sec': 1.0},
    
    # {'task_group': 'walk_all_phases', 'window_sec': 1.0, 'step_sec': 0.2},
    # {'task_group': 'dance_all_phases', 'window_sec': 1.0, 'step_sec': 0.2},
    # {'task_group': 'fix_both_tasks', 'window_sec': 1.0, 'step_sec': 0.2},
    # {'task_group': 'ins_both_tasks', 'window_sec': 1.0, 'step_sec': 0.2},
    # {'task_group': 'fix_and_ins_both_tasks', 'window_sec': 1.0, 'step_sec': 0.2},
    # {'task_group': 'exe_both_tasks', 'window_sec': 1.0, 'step_sec': 0.2},
    # {'task_group': 'all_tasks', 'window_sec': 1.0, 'step_sec': 0.2},
]

RUN_NAME_PREFIX = None
RUN_NAME_SUFFIX = None
STOP_ON_ERROR = True


def build_run_name(run_config, created_at, dataset_config, training_config):
    selected_channels = dataset_config['selected_channels']
    seed = training_config['seed']
    date_tag = created_at.strftime('%Y%m%d_%H%M%S')
    channel_tag = f'ch{len(selected_channels)}'
    window_sec_tag = f"{dataset_config['window_sec']:g}".replace('.', 'p')
    step_sec_tag = f"{dataset_config['step_sec']:g}".replace('.', 'p')
    window_tag = f'win{window_sec_tag}-step{step_sec_tag}'
    name_parts = [
        date_tag,
        run_config['task_group'],
        channel_tag,
        window_tag,
        f'seed{seed}',
    ]
    run_name = '_'.join(name_parts)
    if RUN_NAME_PREFIX:
        run_name = f'{RUN_NAME_PREFIX}_{run_name}'
    if RUN_NAME_SUFFIX:
        run_name = f'{run_name}_{RUN_NAME_SUFFIX}'
    return run_name


def build_dataset_config(run_config):
    dataset_config = deepcopy(DATASET_CONFIG)
    dataset_config['window_sec'] = float(run_config['window_sec'])
    dataset_config['step_sec'] = float(run_config['step_sec'])
    return dataset_config


def initialize_one_run(run_config, split_plan, created_at):
    dataset_config = build_dataset_config(run_config)
    run_name = build_run_name(
        run_config=run_config,
        created_at=created_at,
        dataset_config=dataset_config,
        training_config=TRAINING_CONFIG,
    )
    return initialize_run(
        results_root=RESULTS_ROOT,
        task_group=run_config['task_group'],
        dataset_config=dataset_config,
        subjects=SUBJECTS,
        split_condition=SPLIT_CONDITION,
        split_plan=split_plan,
        training_config=TRAINING_CONFIG,
        run_name=run_name,
        created_at=created_at,
    )


def main():
    created_at = datetime.now().astimezone()
    split_plan = create_split_plan(
        subjects=SUBJECTS,
        split_condition=SPLIT_CONDITION,
        n_splits=N_SPLITS,
        seed=TRAINING_CONFIG['seed'],
    )

    results = []
    errors = []
    for run_config in RUN_CONFIGS:
        try:
            result = initialize_one_run(
                run_config=run_config,
                split_plan=split_plan,
                created_at=created_at,
            )
            results.append(result)
            print(f"Initialized run root: {result['run_root']}")
            print(f"Pipeline config: {result['pipeline_config_path']}")
        except Exception as error:
            errors.append({
                'task_group': run_config.get('task_group'),
                'window_sec': run_config.get('window_sec'),
                'step_sec': run_config.get('step_sec'),
                'error': repr(error),
            })
            print(f'ERROR: run_config={run_config}: {error}')
            if STOP_ON_ERROR:
                raise

    if errors:
        print('\nFinished with errors:')
        for error in errors:
            print(
                f" - {error['task_group']} | "
                f"win={error['window_sec']} | "
                f"step={error['step_sec']} | "
                f"{error['error']}"
            )
    else:
        print('\nAll selected runs are initialized.')

    if results:
        print('\nInitialized run roots:')
        for result in results:
            print(f" - {Path(result['run_root'])}")


if __name__ == '__main__':
    main()
