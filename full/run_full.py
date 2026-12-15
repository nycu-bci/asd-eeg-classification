import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from full.full_train import Full


RUN_ROOT = Path('/mnt/home/2024/poshiang/ASD_v1/output/20260917_215411_walk_fix_ch14_win1-step0p5_seed911')
MODEL_NAME = 'EEGNet'


def load_json(path):
    with open(path, 'r', encoding='utf-8') as file:
        return json.load(file)


def run_full(run_root, model_name):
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
            'Run pilot first or set fixed_params before full training.'
        )

    dataset_config = pipeline_config['dataset']
    training_config = pipeline_config['training']

    full = Full(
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
        epochs=training_config['full_epochs'],
        use_weighting=training_config['use_weighting'],
        asd_weight_multiplier=training_config.get('asd_weight_multiplier', 1.0),
        run_permutation_test=training_config['run_permutation_test'],
        sampling_config=training_config.get('sampling_config'),
    )
    full.load_dataset()
    full.train()

    return {
        'run_root': run_root,
        'model_root': model_root,
        'pipeline_config_path': pipeline_config_path,
        'model_config_path': model_config_path,
        'full_root': model_root / 'full',
    }


def main():
    result = run_full(
        run_root=RUN_ROOT,
        model_name=MODEL_NAME,
    )
    print(f"Full train complete: {result['full_root']}")


if __name__ == '__main__':
    main()
