"""Reusable helpers for aggregating model metrics across random seeds."""

import sys
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.compare_test_results import (
    LEVEL_SHEETS,
    METRIC_COLUMNS,
    load_item_context,
    load_item_metrics,
)


SEED_RESULT_COLUMNS = [
    'run_name',
    'seed',
    'model_name',
]

MEAN_STD_CONTEXT_COLUMNS = [
    'model_name',
    'n_seeds',
    'seeds',
]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def format_decimal(value):
    return f'{float(value):g}'.replace('.', 'p')


def build_experiment_key(context, pipeline_config):
    selected_channels = pipeline_config['dataset'].get('selected_channels', [])
    channel_tag = f'ch{len(selected_channels)}'
    window_tag = (
        f"win{format_decimal(context['window_sec'])}-"
        f"step{format_decimal(context['step_sec'])}"
    )
    split_tag = f"split{context['split_condition']}"
    weight_tag = f"weight{format_decimal(context['asd_weight_multiplier'])}"
    return '_'.join([
        str(context['task_group']),
        channel_tag,
        window_tag,
        split_tag,
        weight_tag,
    ])


def discover_model_names(run_root):
    run_root = Path(run_root)
    model_names = []
    for model_root in sorted(path for path in run_root.iterdir() if path.is_dir()):
        model_name = model_root.name
        metrics_path = model_root / 'test' / f'{model_name}_test_metrics.xlsx'
        if metrics_path.exists():
            model_names.append(model_name)
    if not model_names:
        raise ValueError(f'No tested model folders found under: {run_root}')
    return model_names


def build_items(run_roots):
    items = []
    for run_root in run_roots:
        run_root = Path(run_root)
        for model_name in discover_model_names(run_root):
            items.append({
                'label': f'{run_root.name}_{model_name}',
                'run_root': run_root,
                'model_name': model_name,
            })
    return items


def load_seed_rows(items):
    rows = []
    item_contexts = []
    run_model_map = {}

    for item in items:
        item_context = load_item_context(item)
        context = item_context['context']
        experiment_key = build_experiment_key(context, item_context['pipeline_config'])
        context['experiment_key'] = experiment_key
        item_contexts.append(item_context)

        run_name = context['run_name']
        run_model_map.setdefault(run_name, set()).add(context['model_name'])

        for row in load_item_metrics(item_context):
            row['experiment_key'] = experiment_key
            rows.append(row)

    return rows, item_contexts, run_model_map


def build_seed_table(metrics_df, level):
    level_df = metrics_df[metrics_df['level'] == level].copy()
    level_df = level_df.sort_values(
        by=['run_name', 'seed', 'model_name'],
        ascending=[True, True, True],
    )
    columns = [
        column
        for column in SEED_RESULT_COLUMNS + METRIC_COLUMNS
        if column in level_df.columns
    ]
    return level_df[columns]


def build_mean_std_table(seed_df):
    summary_rows = []
    for _, group_df in seed_df.groupby(['model_name'], dropna=False):
        row = {
            'model_name': group_df['model_name'].iloc[0],
            'n_seeds': group_df['seed'].nunique(),
            'seeds': ', '.join(str(seed) for seed in sorted(group_df['seed'].unique())),
        }

        for metric in METRIC_COLUMNS:
            if metric not in group_df.columns:
                continue
            row[f'{metric}_mean'] = group_df[metric].mean()
            row[f'{metric}_std'] = group_df[metric].std()

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    if summary_df.empty:
        return summary_df

    summary_df = summary_df.sort_values(
        by=['macro_f1_mean', 'balanced_accuracy_mean', 'balance_gap_mean'],
        ascending=[False, False, True],
    )

    metric_columns = []
    for metric in METRIC_COLUMNS:
        mean_column = f'{metric}_mean'
        std_column = f'{metric}_std'
        if mean_column in summary_df.columns:
            metric_columns.append(mean_column)
        if std_column in summary_df.columns:
            metric_columns.append(std_column)

    columns = [
        column
        for column in MEAN_STD_CONTEXT_COLUMNS + metric_columns
        if column in summary_df.columns
    ]
    return summary_df[columns]


def build_run_check(item_contexts, run_model_map):
    run_contexts = {}
    for item_context in item_contexts:
        context = item_context['context']
        run_name = context['run_name']
        if run_name not in run_contexts:
            run_contexts[run_name] = {
                'run_name': run_name,
                'run_root': str(item_context['run_root']),
                'experiment_key': context['experiment_key'],
                'seed': context['seed'],
                'task_group': context['task_group'],
                'window_sec': context['window_sec'],
                'step_sec': context['step_sec'],
                'split_condition': context['split_condition'],
                'asd_weight_multiplier': context['asd_weight_multiplier'],
                'n_splits': context['n_splits'],
            }

    rows = []
    for run_name in sorted(run_contexts):
        row = dict(run_contexts[run_name])
        rows.append(row)

    return pd.DataFrame(rows)


def save_comparison_config(output_dir, comparison_name, run_roots, item_contexts):
    config = {
        'comparison_name': comparison_name,
        'output_dir': str(output_dir),
        'run_roots': [str(Path(run_root)) for run_root in run_roots],
        'sources': [
            {
                'run_root': str(context['run_root']),
                'model_root': str(context['model_root']),
                'metrics_path': str(context['metrics_path']),
                'pipeline_config_path': str(context['pipeline_config_path']),
                'model_config_path': str(context['model_config_path']),
            }
            for context in item_contexts
        ],
    }
    write_json(output_dir / 'comparison_config.json', config)


def save_seed_comparison(output_dir, metrics_df, run_check_df):
    metrics_path = output_dir / 'seed_comparison_metrics.xlsx'
    with pd.ExcelWriter(metrics_path, engine='openpyxl') as writer:
        for level, sheet_prefix in LEVEL_SHEETS.items():
            seed_table = build_seed_table(metrics_df, level)
            if level == 'subject_equal_context' and seed_table.empty:
                continue
            mean_std_table = build_mean_std_table(seed_table)
            seed_table.to_excel(writer, sheet_name=f'{sheet_prefix}_Seed_Results', index=False)
            mean_std_table.to_excel(writer, sheet_name=f'{sheet_prefix}_Mean_Std', index=False)

        run_check_df.to_excel(writer, sheet_name='Run_Check', index=False)
    return metrics_path


def compare_models_across_seeds(run_roots, output_root, comparison_name):
    output_dir = Path(output_root) / comparison_name
    output_dir.mkdir(parents=True, exist_ok=True)

    items = build_items(run_roots)
    rows, item_contexts, run_model_map = load_seed_rows(items)
    metrics_df = pd.DataFrame(rows)
    run_check_df = build_run_check(item_contexts, run_model_map)

    save_comparison_config(output_dir, comparison_name, run_roots, item_contexts)
    metrics_path = save_seed_comparison(output_dir, metrics_df, run_check_df)

    return {
        'output_dir': output_dir,
        'metrics_path': metrics_path,
        'config_path': output_dir / 'comparison_config.json',
    }
