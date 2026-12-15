import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from test_xai.test_xai_model import TestXAI


RUN_ROOT = Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20260926_185525_ins_both_tasks_ch14_win1-step1_seed911')
MODEL_NAME = 'EEGMiner'
RUN_TSNE = True

XAI_CONFIG = {
    'method': 'saliency',
    'sample_filter': 'correct_only',
    'attribution_target': 1,
    'primary_xai_variant': 'absolute_normalized',
    'freq_bands': ['all', 'delta', 'theta', 'alpha', 'beta', 'gamma'],
    'smoothgrad_samples': 16,
}


def load_json(path):
    with open(path, 'r', encoding='utf-8') as file:
        return json.load(file)


def run_test_xai(run_root, model_name, run_tsne=True, xai_config=None):
    run_root = Path(run_root)
    model_root = run_root / model_name
    pipeline_config_path = run_root / 'config' / 'pipeline_config.json'
    model_config_path = model_root / 'config' / 'model_config.json'

    if not pipeline_config_path.exists():
        raise ValueError(f'Pipeline config not found: {pipeline_config_path}')
    if not model_config_path.exists():
        raise ValueError(f'Model config not found: {model_config_path}')

    pipeline_config = load_json(pipeline_config_path)
    model_config = load_json(model_config_path)

    if model_config['fixed_params'] is None:
        raise ValueError(
            f"{model_name} fixed_params is null in {model_config_path}. "
            'Run pilot/full before testing with XAI.'
        )

    dataset_config = pipeline_config['dataset']
    training_config = pipeline_config['training']

    for model_id in pipeline_config['split_plan']:
        model_path = model_root / 'full' / model_id / f'{model_name}_{model_id}_best_model.pth'
        if not model_path.exists():
            raise ValueError(f'Full model weight not found: {model_path}')

    tester = TestXAI(
        model_root=model_root,
        model_name=model_config['model_name'],
        split_plan=pipeline_config['split_plan'],
        fixed_params=model_config['fixed_params'],
        dataset_paths=dataset_config['dataset_paths'],
        task_group=pipeline_config['task']['task_group'],
        full_channels=dataset_config['full_channels'],
        selected_channels=dataset_config['selected_channels'],
        full_bands=dataset_config['full_bands'],
        selected_bands=dataset_config['selected_bands'],
        window_sec=dataset_config['window_sec'],
        step_sec=dataset_config['step_sec'],
        sfreq=dataset_config['sfreq'],
        seed=training_config['seed'],
        run_permutation_test=training_config['run_permutation_test'],
        run_tsne=run_tsne,
        xai_config=xai_config,
    )
    tester.load_dataset()
    tester.test()

    return {
        'run_root': run_root,
        'model_root': model_root,
        'pipeline_config_path': pipeline_config_path,
        'model_config_path': model_config_path,
        'test_xai_root': model_root / 'test_xai',
    }


def main():
    result = run_test_xai(
        run_root=RUN_ROOT,
        model_name=MODEL_NAME,
        run_tsne=RUN_TSNE,
        xai_config=XAI_CONFIG,
    )
    print(f"Test XAI complete: {result['test_xai_root']}")


if __name__ == '__main__':
    main()
