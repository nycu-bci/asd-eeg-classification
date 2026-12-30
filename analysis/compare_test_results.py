"""Reusable helpers for comparing test metrics across runs and models."""

import json
from pathlib import Path

import pandas as pd

from config.task_groups import TASK_GROUPS


LEVEL_SHEETS = {
    'segment': 'Segment',
    'trial': 'Trial',
    'subject': 'Subject',
    'subject_equal_context': 'Equal_Context',
}

METRIC_COLUMNS = [
    'accuracy',
    'balanced_accuracy',
    'macro_f1',
    'macro_precision',
    'balance_gap',
    'sensitivity',
    'specificity',
    'asd_f2',
    'asd_precision',
    'control_precision',
    'asd_f1',
    'control_f1',
    'n_asd',
    'n_control',
    'tp',
    'fp',
    'tn',
    'fn',
]

CONTEXT_COLUMNS = [
    'label',
    'run_name',
    'model_name',
    'task_group',
    'window_sec',
    'step_sec',
    'seed',
    'split_condition',
    'fixed_lr',
    'fixed_batch_size',
    'asd_weight_multiplier',
    'n_splits',
]

SUBJECT_SUMMARY_COLUMNS = [
    'rank',
    'label',
    'run_name',
    'model_name',
    'task_group',
    'window_sec',
    'step_sec',
    'seed',
    'fixed_lr',
    'fixed_batch_size',
    'asd_weight_multiplier',
    'macro_f1',
    'balanced_accuracy',
    'balance_gap',
    'sensitivity',
    'specificity',
    'asd_f2',
    'accuracy',
    'n_asd',
    'n_control',
]


def load_json(path):
    with open(path, 'r', encoding='utf-8') as file:
        return json.load(file)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def normalize_item(item):
    normalized = dict(item)
    normalized['run_root'] = Path(normalized['run_root'])
    if 'label' not in normalized:
        normalized['label'] = f"{normalized['run_root'].name}_{normalized['model_name']}"
    return normalized


def load_item_context(item):
    run_root = Path(item['run_root'])
    model_name = item['model_name']
    model_root = run_root / model_name
    pipeline_config_path = run_root / 'config' / 'pipeline_config.json'
    model_config_path = model_root / 'config' / 'model_config.json'
    metrics_path = model_root / 'test' / f'{model_name}_test_metrics.xlsx'

    if not pipeline_config_path.exists():
        raise ValueError(f'Pipeline config not found: {pipeline_config_path}')
    if not model_config_path.exists():
        raise ValueError(f'Model config not found: {model_config_path}')
    if not metrics_path.exists():
        raise ValueError(f'Test metrics file not found: {metrics_path}')

    pipeline_config = load_json(pipeline_config_path)
    model_config = load_json(model_config_path)
    fixed_params = model_config.get('fixed_params') or {}

    return {
        'label': item['label'],
        'run_root': run_root,
        'model_root': model_root,
        'pipeline_config_path': pipeline_config_path,
        'model_config_path': model_config_path,
        'metrics_path': metrics_path,
        'pipeline_config': pipeline_config,
        'model_config': model_config,
        'context': {
            'label': item['label'],
            'run_name': pipeline_config['run']['run_name'],
            'model_name': model_config['model_name'],
            'task_group': pipeline_config['task']['task_group'],
            'window_sec': pipeline_config['dataset']['window_sec'],
            'step_sec': pipeline_config['dataset']['step_sec'],
            'seed': pipeline_config['training']['seed'],
            'split_condition': pipeline_config.get('split_condition'),
            'fixed_lr': fixed_params.get('lr'),
            'fixed_batch_size': fixed_params.get('batch_size'),
            'asd_weight_multiplier': pipeline_config['training'].get('asd_weight_multiplier', 1.0),
            'n_splits': len(pipeline_config['split_plan']),
        },
    }


def load_item_metrics(item_context):
    metrics_path = item_context['metrics_path']
    task_group = item_context['context']['task_group']
    with pd.ExcelFile(metrics_path) as workbook:
        metrics_df = workbook.parse('Overall_Metrics')
        sheet = 'Equal_Context_Overall_Metrics'
        if len(TASK_GROUPS.get(task_group, ())) > 1 and sheet in workbook.sheet_names:
            equal_context = workbook.parse(sheet)
            if equal_context['level'].tolist() != ['subject']:
                raise ValueError(f'Expected one subject row in {sheet}: {metrics_path}')
            metrics_df = pd.concat(
                [metrics_df, equal_context.assign(level='subject_equal_context')],
                ignore_index=True,
            )
    rows = []
    for _, metric_row in metrics_df.iterrows():
        row = dict(item_context['context'])
        for column in metric_row.index:
            row[column] = metric_row[column]
        tp = float(row['tp'])
        fp = float(row['fp'])
        fn = float(row['fn'])
        f2_denominator = (5 * tp) + (4 * fn) + fp
        row['asd_f2'] = (5 * tp / f2_denominator) if f2_denominator else 0.0
        row['balance_gap'] = abs(row['sensitivity'] - row['specificity'])
        rows.append(row)
    return rows


def build_level_tables(rows):
    metrics_df = pd.DataFrame(rows)
    level_tables = {}
    for level, sheet_name in LEVEL_SHEETS.items():
        level_df = metrics_df[metrics_df['level'] == level].copy()
        level_df = level_df.sort_values(
            by=['macro_f1', 'balanced_accuracy', 'balance_gap'],
            ascending=[False, False, True],
        )
        columns = [column for column in CONTEXT_COLUMNS + METRIC_COLUMNS if column in level_df.columns]
        level_tables[sheet_name] = level_df[columns]
    return level_tables


def build_subject_summary(subject_df):
    summary_df = subject_df.copy()
    summary_df = summary_df.sort_values(
        by=['macro_f1', 'balanced_accuracy', 'balance_gap'],
        ascending=[False, False, True],
    )
    summary_df.insert(0, 'rank', range(1, len(summary_df) + 1))
    columns = [column for column in SUBJECT_SUMMARY_COLUMNS if column in summary_df.columns]
    return summary_df[columns]


def save_comparison_config(output_dir, comparison_name, items, item_contexts):
    config = {
        'comparison_name': comparison_name,
        'output_dir': str(output_dir),
        'items': [
            {
                'label': item['label'],
                'run_root': str(item['run_root']),
                'model_name': item['model_name'],
            }
            for item in items
        ],
        'sources': [
            {
                'label': context['label'],
                'run_root': str(context['run_root']),
                'model_root': str(context['model_root']),
                'pipeline_config_path': str(context['pipeline_config_path']),
                'model_config_path': str(context['model_config_path']),
                'metrics_path': str(context['metrics_path']),
            }
            for context in item_contexts
        ],
    }
    write_json(output_dir / 'comparison_config.json', config)


def save_comparison_metrics(output_dir, level_tables, subject_summary):
    metrics_path = output_dir / 'comparison_metrics.xlsx'
    with pd.ExcelWriter(metrics_path, engine='openpyxl') as writer:
        for sheet_name in ['Segment', 'Trial', 'Subject']:
            level_tables[sheet_name].to_excel(writer, sheet_name=sheet_name, index=False)
        subject_summary.to_excel(writer, sheet_name='Subject_Summary', index=False)
        equal_context = level_tables['Equal_Context']
        if not equal_context.empty:
            equal_context.to_excel(writer, sheet_name='Equal_Context', index=False)
            build_subject_summary(equal_context).to_excel(
                writer, sheet_name='Equal_Context_Summary', index=False
            )
    return metrics_path


def compare_test_results(output_root, comparison_name, items):
    output_root = Path(output_root)
    output_dir = output_root / comparison_name
    output_dir.mkdir(parents=True, exist_ok=True)

    normalized_items = [normalize_item(item) for item in items]
    item_contexts = [load_item_context(item) for item in normalized_items]

    rows = []
    for item_context in item_contexts:
        rows.extend(load_item_metrics(item_context))

    level_tables = build_level_tables(rows)
    subject_summary = build_subject_summary(level_tables['Subject'])

    save_comparison_config(output_dir, comparison_name, normalized_items, item_contexts)
    metrics_path = save_comparison_metrics(output_dir, level_tables, subject_summary)

    return {
        'output_dir': output_dir,
        'metrics_path': metrics_path,
        'config_path': output_dir / 'comparison_config.json',
    }
