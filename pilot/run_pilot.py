import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pilot.pilot_train import Pilot


RUN_ROOT = Path('/mnt/home/2024/poshiang/ASD_v1/output/20260917_215411_walk_fix_ch14_win1-step0p5_seed911')
MODEL_NAME = 'SCCNet'


def load_json(path):
    with open(path, 'r', encoding='utf-8') as file:
        return json.load(file)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def run_pilot(run_root, model_name):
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

    if model_config['fixed_params'] is not None:
        raise ValueError(
            f"{model_name} already has fixed_params in {model_config_path}. "
            'Pilot search is only needed when fixed_params is null.'
        )

    dataset_config = pipeline_config['dataset']
    training_config = pipeline_config['training']

    pilot = Pilot(
        model_root=model_root,
        model_name=model_config['model_name'],
        split_plan=pipeline_config['split_plan'],
        search_space=model_config['search_space'],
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
        epochs=training_config['pilot_epochs'],
        use_weighting=training_config['use_weighting'],
        asd_weight_multiplier=training_config.get('asd_weight_multiplier', 1.0),
        run_permutation_test=training_config['run_permutation_test'],
        sampling_config=training_config.get('sampling_config'),
    )
    pilot.load_dataset()
    pilot.train()

    train_config_path = model_root / 'train_config.json'
    if not train_config_path.exists():
        raise ValueError(f'Train config not found after pilot training: {train_config_path}')

    train_config = load_json(train_config_path)
    model_config['fixed_params'] = train_config['train_params']
    model_config['fixed_params_source'] = {
        'source': train_config['config_source'],
        'selected_from': train_config['selected_from'],
    }
    write_json(model_config_path, model_config)

    return {
        'run_root': run_root,
        'model_root': model_root,
        'pipeline_config_path': pipeline_config_path,
        'model_config_path': model_config_path,
        'train_config_path': train_config_path,
        'fixed_params': model_config['fixed_params'],
    }


def main():
    result = run_pilot(
        run_root=RUN_ROOT,
        model_name=MODEL_NAME,
    )
    print(f"Pilot complete: {result['model_root']}")
    print(f"Updated model config: {result['model_config_path']}")
    print(f"Fixed params: {result['fixed_params']}")


if __name__ == '__main__':
    main()
