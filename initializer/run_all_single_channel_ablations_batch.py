from copy import deepcopy
from datetime import datetime

from config import SUBJECTS
from initializer.run_initializer import (
    DATASET_CONFIG,
    N_SPLITS,
    RESULTS_ROOT,
    SPLIT_CONDITION,
    TRAINING_CONFIG,
    initialize_run,
)
from initializer.run_single_channel_ablation import (
    build_single_channel_ablation_config,
)
from utils.split_plan import create_split_plan


# Edit these settings in the same way as initializer/run_initializer_batch.py.

# Every listed channel receives its own remove_<channel> result directory.
CHANNELS_TO_REMOVE = [
    'Fp1',
    'Fp2',
    'F3',
    'Fz',
    'F4',
    'T7',
    'C3',
    'Cz',
    'C4',
    'T8',
    'P3',
    'Pz',
    'P4',
    'PO4',
]

# Keep, remove, or reorder task configurations here.
RUN_CONFIGS = [
    {'task_group': 'walk_fix', 'window_sec': 1.0, 'step_sec': 1.0},
    {'task_group': 'dance_fix', 'window_sec': 1.0, 'step_sec': 1.0},
    {'task_group': 'walk_ins', 'window_sec': 3.0, 'step_sec': 1.0},
    {'task_group': 'dance_ins', 'window_sec': 3.0, 'step_sec': 1.0},
    {'task_group': 'walk_exe', 'window_sec': 4.0, 'step_sec': 1.0},
    {'task_group': 'dance_exe', 'window_sec': 4.0, 'step_sec': 1.0},
    
    {'task_group': 'walk_all_phases', 'window_sec': 1.0, 'step_sec': 1.0},
    {'task_group': 'dance_all_phases', 'window_sec': 1.0, 'step_sec': 1.0},
    {'task_group': 'fix_both_tasks', 'window_sec': 1.0, 'step_sec': 1.0},
    {'task_group': 'ins_both_tasks', 'window_sec': 1.0, 'step_sec': 1.0},
    {'task_group': 'fix_and_ins_both_tasks', 'window_sec': 1.0, 'step_sec': 1.0},
    {'task_group': 'exe_both_tasks', 'window_sec': 1.0, 'step_sec': 1.0},
    {'task_group': 'all_tasks', 'window_sec': 1.0, 'step_sec': 1.0},
]

SEED = 511
OUTPUT_ROOT = RESULTS_ROOT / 'single_channel_ablation'
RUN_NAME_PREFIX = None
STOP_ON_ERROR = True


def validate_settings():
    full_channels = list(DATASET_CONFIG['full_channels'])
    unknown_channels = set(CHANNELS_TO_REMOVE) - set(full_channels)
    if unknown_channels:
        raise ValueError(
            f'Unknown channels: {sorted(unknown_channels)}. '
            f'Valid channels: {full_channels}'
        )

    duplicate_channels = {
        channel
        for channel in CHANNELS_TO_REMOVE
        if CHANNELS_TO_REMOVE.count(channel) > 1
    }
    if duplicate_channels:
        raise ValueError(
            f'Duplicate channels in CHANNELS_TO_REMOVE: {sorted(duplicate_channels)}'
        )

    if not CHANNELS_TO_REMOVE:
        raise ValueError('CHANNELS_TO_REMOVE must contain at least one channel.')
    if not RUN_CONFIGS:
        raise ValueError('RUN_CONFIGS must contain at least one task configuration.')

    required_fields = {'task_group', 'window_sec', 'step_sec'}
    for run_config in RUN_CONFIGS:
        missing_fields = required_fields - set(run_config)
        if missing_fields:
            raise ValueError(
                f'RUN_CONFIGS entry is missing {sorted(missing_fields)}: {run_config}'
            )
        if float(run_config['window_sec']) <= 0 or float(run_config['step_sec']) <= 0:
            raise ValueError(
                f'window_sec and step_sec must be positive: {run_config}'
            )


def build_run_name(channel, run_config, dataset_config, created_at):
    date_tag = created_at.strftime('%Y%m%d_%H%M%S')
    task_group = run_config['task_group']
    channel_count = len(dataset_config['selected_channels'])
    window_tag = f"{dataset_config['window_sec']:g}".replace('.', 'p')
    step_tag = f"{dataset_config['step_sec']:g}".replace('.', 'p')
    parts = [
        date_tag,
        task_group,
        f'remove-{channel}',
        f'ch{channel_count}',
        f'win{window_tag}-step{step_tag}',
        f'seed{SEED}',
    ]
    if RUN_NAME_PREFIX:
        parts.insert(0, RUN_NAME_PREFIX)
    return '_'.join(parts)


def main():
    validate_settings()
    created_at = datetime.now().astimezone()

    training_config = deepcopy(TRAINING_CONFIG)
    training_config['seed'] = SEED
    training_config['sampling_config']['seed'] = SEED

    # All channel ablations use the same subject-level split plan.
    split_plan = create_split_plan(
        subjects=SUBJECTS,
        split_condition=SPLIT_CONDITION,
        n_splits=N_SPLITS,
        seed=SEED,
    )

    results = []
    errors = []
    for channel in CHANNELS_TO_REMOVE:
        channel_results_root = OUTPUT_ROOT / f'remove_{channel}'
        print(f'\n========== REMOVE CHANNEL: {channel} ==========')

        for run_config in RUN_CONFIGS:
            try:
                dataset_config = build_single_channel_ablation_config(
                    channel=channel,
                    window_sec=run_config['window_sec'],
                    step_sec=run_config['step_sec'],
                )
                run_name = build_run_name(
                    channel=channel,
                    run_config=run_config,
                    dataset_config=dataset_config,
                    created_at=created_at,
                )
                result = initialize_run(
                    results_root=channel_results_root,
                    task_group=run_config['task_group'],
                    dataset_config=dataset_config,
                    subjects=SUBJECTS,
                    split_condition=SPLIT_CONDITION,
                    split_plan=split_plan,
                    training_config=training_config,
                    run_name=run_name,
                    created_at=created_at,
                )
                results.append(result)
                print(f"Initialized run root: {result['run_root']}")
                print(f"Pipeline config: {result['pipeline_config_path']}")
            except Exception as error:
                errors.append({
                    'channel': channel,
                    'task_group': run_config.get('task_group'),
                    'error': repr(error),
                })
                print(
                    f"ERROR: channel={channel}, "
                    f"task_group={run_config.get('task_group')}: {error}"
                )
                if STOP_ON_ERROR:
                    raise

    print('\n========== INITIALIZATION SUMMARY ==========')
    print(f'Channels requested: {len(CHANNELS_TO_REMOVE)}')
    print(f'Task configurations per channel: {len(RUN_CONFIGS)}')
    print(f'Run configurations created: {len(results)}')
    print(f'Output root: {OUTPUT_ROOT}')

    if errors:
        print('\nFinished with errors:')
        for error in errors:
            print(
                f" - {error['channel']} | {error['task_group']} | "
                f"{error['error']}"
            )
    else:
        print('\nAll selected single-channel ablation runs are initialized.')


if __name__ == '__main__':
    main()
