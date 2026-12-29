import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MODEL_SEARCH_SPACES


RUN_ROOT = Path('/mnt/home/2024/poshiang/ASD_v1/output/20260917_215411_walk_fix_ch14_win1-step0p5_seed911')
MODEL_NAME = 'SCCNet'
FIXED_PARAMS = None


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def initialize_model(run_root, model_name, fixed_params=None):
    run_root = Path(run_root)
    pipeline_config_path = run_root / 'config' / 'pipeline_config.json'
    if not pipeline_config_path.exists():
        raise ValueError(
            f'Run config not found: {pipeline_config_path}. '
            'Please run initializer/run_initializer.py first and set RUN_ROOT to that run folder.'
        )

    search_space = MODEL_SEARCH_SPACES.get(
        model_name,
        MODEL_SEARCH_SPACES['default'],
    )

    model_root = run_root / model_name
    model_config_dir = model_root / 'config'
    for stage_name in ['pilot', 'full', 'test']:
        (model_root / stage_name).mkdir(parents=True, exist_ok=True)

    model_config = {
        'model_name': model_name,
        'fixed_params': fixed_params,
        'search_space': search_space,
    }

    model_config_path = model_config_dir / 'model_config.json'
    write_json(model_config_path, model_config)

    return {
        'run_root': run_root,
        'model_root': model_root,
        'model_config_dir': model_config_dir,
        'model_config_path': model_config_path,
        'model_config': model_config,
    }


def main():
    result = initialize_model(
        run_root=RUN_ROOT,
        model_name=MODEL_NAME,
        fixed_params=FIXED_PARAMS,
    )
    print(f"Initialized model root: {result['model_root']}")
    print(f"Model config: {result['model_config_path']}")


if __name__ == '__main__':
    main()
