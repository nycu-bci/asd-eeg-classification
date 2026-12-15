from pathlib import Path

from analysis.compare_test_results import compare_test_results


RUN_ROOTS = [
    Path('/mnt/home/2024/poshiang/ASD_v1/output/CHANGE_ME_RUN_1'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/CHANGE_ME_RUN_2'),
]
MODEL_NAME = 'EEGNet'

OUTPUT_ROOT = Path('/mnt/home/2024/poshiang/ASD_v1/analysis_output')
COMPARISON_NAME = 'CHANGE_ME'


def build_items(run_roots, model_name):
    return [
        {
            'label': Path(run_root).name,
            'run_root': Path(run_root),
            'model_name': model_name,
        }
        for run_root in run_roots
    ]


def main():
    result = compare_test_results(
        output_root=OUTPUT_ROOT,
        comparison_name=COMPARISON_NAME,
        items=build_items(RUN_ROOTS, MODEL_NAME),
    )
    print(f"Comparison complete: {result['output_dir']}")
    print(f"Metrics: {result['metrics_path']}")


if __name__ == '__main__':
    main()
