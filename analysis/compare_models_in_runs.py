import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.compare_test_results import compare_test_results


RUN_ROOTS = [
    Path('/mnt/home/2024/poshiang/ASD_v1/output/20260923_221523_walk_fix_ch14_win1-step0p5_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/20260923_221534_dance_fix_ch14_win1-step0p5_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/20260923_221548_walk_ins_ch14_win3-step0p5_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/20260923_221602_dance_ins_ch14_win3-step0p5_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/20260923_221618_walk_exe_ch14_win4-step0p5_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/20260923_221626_dance_exe_ch14_win4-step0p5_seed911'),
    
    Path('/mnt/home/2024/poshiang/ASD_v1/output/20260924_114001_fix_both_tasks_ch14_win1-step0p5_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/20260924_114118_ins_both_tasks_ch14_win3-step0p5_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/20260924_114133_exe_both_tasks_ch14_win4-step0p5_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/20260925_234006_walk_all_phases_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/20260925_234016_dance_all_phases_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/20260925_234036_all_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/20260926_185514_fix_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/20260926_185525_ins_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/20260926_185532_exe_both_tasks_ch14_win1-step1_seed911'),
]

OUTPUT_ROOT = Path('/mnt/home/2024/poshiang/ASD_v1/analysis_output')
COMPARISON_NAME_PREFIX = None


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


def build_comparison_name(run_root):
    run_root = Path(run_root)
    if COMPARISON_NAME_PREFIX:
        return f'{COMPARISON_NAME_PREFIX}_{run_root.name}'
    return run_root.name


def main():
    for run_root in RUN_ROOTS:
        comparison_name = build_comparison_name(run_root)
        result = compare_test_results(
            output_root=OUTPUT_ROOT,
            comparison_name=comparison_name,
            items=build_items(run_root),
        )
        print(f"Comparison complete: {result['output_dir']}")
        print(f"Metrics: {result['metrics_path']}")


if __name__ == '__main__':
    main()
