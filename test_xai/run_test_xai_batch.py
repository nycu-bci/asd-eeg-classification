import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from test_xai.run_test_xai import run_test_xai


RUN_ROOTS = [
    Path('/mnt/home/2024/poshiang/ASD_v1/output/CHANGE_ME_RUN_ROOT'),
]

MODEL_NAMES = [
    'EEGMiner',
    # 'SCCNet',
    # 'EEGMinerSCCResidual01',
]
# MODEL_NAMES = 'all'

RUN_TSNE = True
STOP_ON_ERROR = True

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


def discover_model_names(run_root):
    run_root = Path(run_root)
    model_names = []
    for path in sorted(run_root.iterdir()):
        model_config_path = path / 'config' / 'model_config.json'
        if path.is_dir() and model_config_path.exists():
            model_config = load_json(model_config_path)
            model_names.append(model_config.get('model_name', path.name))
    return model_names


def get_model_names(run_root):
    if MODEL_NAMES == 'all':
        return discover_model_names(run_root)
    return list(MODEL_NAMES)


def run_one_model_xai(run_root, model_name):
    print(f'\n========== RUN: {run_root}')
    print(f'========== MODEL: {model_name}')
    print('--- test_xai')
    result = run_test_xai(
        run_root=run_root,
        model_name=model_name,
        run_tsne=RUN_TSNE,
        xai_config=XAI_CONFIG,
    )
    print(f"   test_xai complete: {result['test_xai_root']}")


def main():
    errors = []
    for run_root in RUN_ROOTS:
        for model_name in get_model_names(run_root):
            try:
                run_one_model_xai(Path(run_root), model_name)
            except Exception as error:
                errors.append({
                    'run_root': str(run_root),
                    'model_name': model_name,
                    'error': repr(error),
                })
                print(f'ERROR: run_root={run_root}, model={model_name}: {error}')
                if STOP_ON_ERROR:
                    raise

    if errors:
        print('\nFinished with errors:')
        for error in errors:
            print(f" - {error['run_root']} | {error['model_name']} | {error['error']}")
    else:
        print('\nAll selected test XAI runs are complete.')


if __name__ == '__main__':
    main()
