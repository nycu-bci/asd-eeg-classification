import argparse
from copy import deepcopy
from datetime import datetime
from pathlib import Path

from config import SUBJECTS
from initializer.run_initializer import (
    DATASET_CONFIG,
    N_SPLITS,
    RESULTS_ROOT,
    SPLIT_CONDITION,
    TRAINING_CONFIG,
    initialize_run,
)
from initializer.run_initializer_batch import RUN_CONFIGS
from initializer.run_single_channel_ablation import (
    build_single_channel_ablation_config,
)
from utils.split_plan import create_split_plan


STOP_ON_ERROR = True


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            'Initialize the six single-task runs for one single-channel '
            'ablation. The same channel is removed from every run.'
        )
    )
    parser.add_argument(
        '--channel',
        required=True,
        choices=DATASET_CONFIG['full_channels'],
        help='The one channel to remove from all six task configurations.',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=TRAINING_CONFIG['seed'],
        help='Training and split seed shared by all initialized runs.',
    )
    parser.add_argument(
        '--results-root',
        type=Path,
        default=RESULTS_ROOT,
        help=(
            'Base results directory. By default, runs are grouped under '
            '<results-root>/single_channel_ablation/remove_<channel>.'
        ),
    )
    parser.add_argument(
        '--run-name-prefix',
        default=None,
        help='Optional prefix added to every generated run name.',
    )
    parser.add_argument(
        '--continue-on-error',
        action='store_true',
        help='Continue initializing later task configurations after an error.',
    )
    parser.add_argument(
        '--flat-output',
        action='store_true',
        help='Create run folders directly under results-root instead of grouping by channel.',
    )
    return parser.parse_args()


def build_run_name(
    channel,
    run_config,
    dataset_config,
    training_config,
    created_at,
    prefix=None,
):
    date_tag = created_at.strftime('%Y%m%d_%H%M%S')
    task_group = run_config['task_group']
    channel_count = len(dataset_config['selected_channels'])
    window_tag = f"{dataset_config['window_sec']:g}".replace('.', 'p')
    step_tag = f"{dataset_config['step_sec']:g}".replace('.', 'p')
    seed = training_config['seed']
    parts = [
        date_tag,
        task_group,
        f'remove-{channel}',
        f'ch{channel_count}',
        f'win{window_tag}-step{step_tag}',
        f'seed{seed}',
    ]
    if prefix:
        parts.insert(0, prefix)
    return '_'.join(parts)


def initialize_channel_ablation_batch(
    channel,
    seed,
    results_root,
    run_name_prefix=None,
    stop_on_error=STOP_ON_ERROR,
    group_by_channel=True,
):
    created_at = datetime.now().astimezone()
    results_root = Path(results_root)
    if group_by_channel:
        results_root = (
            results_root
            / 'single_channel_ablation'
            / f'remove_{channel}'
        )

    training_config = deepcopy(TRAINING_CONFIG)
    training_config['seed'] = int(seed)
    training_config['sampling_config']['seed'] = int(seed)

    split_plan = create_split_plan(
        subjects=SUBJECTS,
        split_condition=SPLIT_CONDITION,
        n_splits=N_SPLITS,
        seed=seed,
    )

    results = []
    errors = []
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
                training_config=training_config,
                created_at=created_at,
                prefix=run_name_prefix,
            )
            result = initialize_run(
                results_root=results_root,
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
                'window_sec': run_config.get('window_sec'),
                'step_sec': run_config.get('step_sec'),
                'error': repr(error),
            })
            print(f'ERROR: channel={channel}, run_config={run_config}: {error}')
            if stop_on_error:
                raise

    return results, errors


def main():
    args = parse_args()
    results, errors = initialize_channel_ablation_batch(
        channel=args.channel,
        seed=args.seed,
        results_root=args.results_root,
        run_name_prefix=args.run_name_prefix,
        stop_on_error=not args.continue_on_error,
        group_by_channel=not args.flat_output,
    )

    print(f'\nRemoved channel: {args.channel}')
    if results:
        print(f"Grouped results root: {Path(results[0]['run_root']).parent}")
        selected_channels = results[0]['pipeline_config']['dataset']['selected_channels']
        print(f'Selected channels ({len(selected_channels)}): {selected_channels}')
        print('\nInitialized run roots:')
        for result in results:
            print(f" - {result['run_root']}")

    if errors:
        print('\nFinished with errors:')
        for error in errors:
            print(
                f" - {error['channel']} | {error['task_group']} | "
                f"win={error['window_sec']} | step={error['step_sec']} | "
                f"{error['error']}"
            )
    else:
        print('\nAll six single-task channel-ablation runs are initialized.')


if __name__ == '__main__':
    main()
