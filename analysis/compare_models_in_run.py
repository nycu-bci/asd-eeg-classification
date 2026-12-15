import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.compare_test_results import compare_test_results


RUN_ROOT = Path('/mnt/home/2024/poshiang/ASD_v1/output/CHANGE_ME_RUN')

OUTPUT_ROOT = Path('/mnt/home/2024/poshiang/ASD_v1/analysis_output')
COMPARISON_NAME = None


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


def build_items(run_root):
    model_names = discover_model_names(run_root)
    return [
        {
            'label': model_name,
            'run_root': Path(run_root),
            'model_name': model_name,
        }
        for model_name in model_names
    ]


def main():
    comparison_name = COMPARISON_NAME or RUN_ROOT.name
    result = compare_test_results(
        output_root=OUTPUT_ROOT,
        comparison_name=comparison_name,
        items=build_items(RUN_ROOT),
    )
    print(f"Comparison complete: {result['output_dir']}")
    print(f"Metrics: {result['metrics_path']}")


if __name__ == '__main__':
    main()
