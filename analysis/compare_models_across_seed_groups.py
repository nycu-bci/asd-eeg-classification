"""Compare models across seed-based run folders discovered under one root.

Run folders must follow this pattern::

    YYYYMMDD_HHMMSS_<same-config>_seed<seed>

The timestamp and seed are ignored for grouping. Runs with the same config
suffix are combined and summarized across seeds.
"""

import re
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.compare_models_across_seeds import (
    LEVEL_SHEETS,
    build_run_check,
    build_seed_table,
    build_mean_std_table,
    load_seed_rows,
    save_comparison_config,
    save_seed_comparison,
)


INPUT_ROOT = Path(
    r'/mnt/home/2024/poshiang/ASD_v1/output/'
    r'single_task_non_sliding_remove_FP'
)
OUTPUT_ROOT = Path(
    r'/mnt/home/2024/poshiang/ASD_v1/analysis_output/multi_seed/'
    r'single_task_non_sliding/remove_FP_full_bands'
)


RUN_FOLDER_PATTERN = re.compile(
    r'^(?P<timestamp>\d{8}_\d{6})_(?P<config>.+)_seed(?P<seed>\d+)$'
)
TASK_PATTERN = re.compile(r'(?P<task>(?:walk|dance)_(?:fix|ins|exe))')


def parse_run_folder(run_path):
    match = RUN_FOLDER_PATTERN.fullmatch(run_path.name)
    if match is None:
        return None
    return {
        'run_path': run_path,
        'config_suffix': match.group('config'),
        'seed': int(match.group('seed')),
    }


def discover_seed_groups(input_root):
    input_root = Path(input_root)
    if not input_root.exists():
        raise ValueError(f'Input root does not exist: {input_root}')
    if not input_root.is_dir():
        raise ValueError(f'Input root is not a directory: {input_root}')

    groups = {}
    # Search recursively because seed runs may be organized under additional
    # grouping directories. A name match alone is not sufficient: requiring at
    # least one model test-metrics file prevents unrelated timestamped folders
    # from being treated as completed run roots.
    candidate_paths = sorted(
        path
        for path in input_root.rglob('*')
        if path.is_dir() and RUN_FOLDER_PATTERN.fullmatch(path.name)
    )
    for run_path in candidate_paths:
        parsed = parse_run_folder(run_path)
        if parsed is None:
            continue
        if not any(
            model_root.is_dir()
            and (
                model_root
                / 'test'
                / f'{model_root.name}_test_metrics.xlsx'
            ).exists()
            for model_root in run_path.iterdir()
        ):
            continue
        groups.setdefault(parsed['config_suffix'], []).append(parsed)

    if not groups:
        raise ValueError(
            f'No tested seed run folders found recursively under {input_root}. '
            'Expected YYYYMMDD_HHMMSS_<config>_seed<seed>.'
        )
    return groups


def discover_model_names(run_root):
    model_names = []
    for model_root in sorted(path for path in Path(run_root).iterdir() if path.is_dir()):
        model_name = model_root.name
        metrics_path = model_root / 'test' / f'{model_name}_test_metrics.xlsx'
        if metrics_path.exists():
            model_names.append(model_name)
    if not model_names:
        raise ValueError(f'No tested model folders found under: {run_root}')
    return model_names


def build_group_items(group_rows):
    items = []
    for row in group_rows:
        for model_name in discover_model_names(row['run_path']):
            items.append({
                'label': f"{row['run_path'].name}_{model_name}",
                'run_root': row['run_path'],
                'model_name': model_name,
            })
    return items


def get_task_name(config_suffix):
    match = TASK_PATTERN.search(config_suffix)
    return match.group('task') if match else config_suffix


def build_comparison_name(input_root, config_suffix):
    experiment_name = Path(input_root).name
    task_name = get_task_name(config_suffix)
    return f'{experiment_name}_{task_name}_seed_comparison'


def build_comparison_names(input_root, config_suffixes):
    """Build readable names and disambiguate configs sharing one task name."""
    base_names = {
        config_suffix: build_comparison_name(input_root, config_suffix)
        for config_suffix in config_suffixes
    }
    name_counts = {}
    for name in base_names.values():
        name_counts[name] = name_counts.get(name, 0) + 1

    comparison_names = {}
    for config_suffix, base_name in base_names.items():
        if name_counts[base_name] == 1:
            comparison_names[config_suffix] = base_name
            continue

        safe_suffix = re.sub(r'[^A-Za-z0-9._-]+', '_', config_suffix)
        comparison_names[config_suffix] = (
            f'{base_name[:-len("_seed_comparison")]}_{safe_suffix}_seed_comparison'
        )
    return comparison_names


def compare_seed_groups(input_root, output_root):
    input_root = Path(input_root)
    output_root = Path(output_root)
    results = []
    seed_groups = discover_seed_groups(input_root)
    comparison_names = build_comparison_names(input_root, seed_groups)

    for config_suffix, group_rows in seed_groups.items():
        run_roots = [row['run_path'] for row in group_rows]
        comparison_name = comparison_names[config_suffix]
        output_dir = output_root / comparison_name
        output_dir.mkdir(parents=True, exist_ok=True)

        items = build_group_items(group_rows)
        rows, item_contexts, run_model_map = load_seed_rows(items)
        metrics_df = pd.DataFrame(rows)
        run_check_df = build_run_check(item_contexts, run_model_map)

        save_comparison_config(output_dir, comparison_name, run_roots, item_contexts)
        metrics_path = save_seed_comparison(output_dir, metrics_df, run_check_df)

        results.append({
            'config_suffix': config_suffix,
            'comparison_name': comparison_name,
            'n_runs': len(run_roots),
            'seeds': sorted(row['seed'] for row in group_rows),
            'output_dir': output_dir,
            'metrics_path': metrics_path,
        })

    return results


def main():
    results = compare_seed_groups(INPUT_ROOT, OUTPUT_ROOT)
    for result in results:
        print(
            f"Seed comparison complete: {result['comparison_name']} "
            f"({result['n_runs']} runs, seeds={result['seeds']})"
        )
        print(f"Metrics: {result['metrics_path']}")


if __name__ == '__main__':
    main()
