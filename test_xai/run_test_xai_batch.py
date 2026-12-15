import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from test_xai.run_test_xai import run_test_xai


RUN_ROOTS = [
    # # single_task_non_sliding_window
    # # 911
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260917_215411_walk_fix_ch14_win1-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260917_221227_dance_fix_ch14_win1-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260917_221137_walk_ins_ch14_win3-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260917_221243_dance_ins_ch14_win3-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260917_221207_walk_exe_ch14_win4-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260917_221300_dance_exe_ch14_win4-step0p5_seed911'),
    
    # # 811
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145521_walk_fix_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145530_dance_fix_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145603_dance_ins_ch14_win3-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145612_walk_ins_ch14_win3-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145625_walk_exe_ch14_win4-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145633_dance_exe_ch14_win4-step1_seed811'),
     
    # # 711
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145658_walk_fix_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145706_dance_fix_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145720_walk_ins_ch14_win3-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145734_dance_ins_ch14_win3-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20261006_105856_walk_exe_ch14_win4-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145800_dance_exe_ch14_win4-step1_seed711'),
    
    # # 611
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145843_walk_fix_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145850_dance_fix_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145906_walk_ins_ch14_win3-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145913_dance_ins_ch14_win3-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145928_walk_exe_ch14_win4-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145933_dance_exe_ch14_win4-step1_seed611'),
    
    # # 511
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_150026_walk_fix_ch14_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_150030_dance_fix_ch14_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_150042_walk_ins_ch14_win3-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_150046_dance_ins_ch14_win3-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_150100_walk_exe_ch14_win4-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_150105_dance_exe_ch14_win4-step1_seed511'),
        
    # # multi_task_sliding_1_1
    # # 911
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20260925_234006_walk_all_phases_ch14_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20260925_234016_dance_all_phases_ch14_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20260926_185514_fix_both_tasks_ch14_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20260926_185525_ins_both_tasks_ch14_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20260926_185532_exe_both_tasks_ch14_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100601_fix_and_ins_both_tasks_ch14_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20260925_234036_all_tasks_ch14_win1-step1_seed911'),
    
    # # 811
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100619_walk_all_phases_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100627_dance_all_phases_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100635_fix_both_tasks_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100643_ins_both_tasks_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100654_exe_both_tasks_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100701_fix_and_ins_both_tasks_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100709_all_tasks_ch14_win1-step1_seed811'),
    
    # # 711
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100726_walk_all_phases_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100733_dance_all_phases_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100740_fix_both_tasks_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100744_ins_both_tasks_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100749_exe_both_tasks_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100800_fix_and_ins_both_tasks_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100809_all_tasks_ch14_win1-step1_seed711'),
    
    # # 611
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100842_walk_all_phases_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100852_dance_all_phases_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100858_fix_both_tasks_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100904_ins_both_tasks_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100912_exe_both_tasks_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100918_fix_and_ins_both_tasks_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100924_all_tasks_ch14_win1-step1_seed611'),
    
    # # 511
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100944_walk_all_phases_ch14_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100949_dance_all_phases_ch14_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100956_fix_both_tasks_ch14_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_101002_ins_both_tasks_ch14_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_101008_exe_both_tasks_ch14_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_101014_fix_and_ins_both_tasks_ch14_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_101021_all_tasks_ch14_win1-step1_seed511'),
    
    # single_task_sliding_0p7_0p2
    # 911
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20260918_113350_walk_fix_ch14_win0p7-step0p2_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20260918_180336_dance_fix_ch14_win0p7-step0p2_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20260918_114514_walk_ins_ch14_win0p7-step0p2_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20260918_190732_dance_ins_ch14_win0p7-step0p2_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20260918_144406_walk_exe_ch14_win0p7-step0p2_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20260918_190855_dance_exe_ch14_win0p7-step0p2_seed911'),
    
    # 811
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_113218_walk_fix_ch14_win0p7-step0p2_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114032_dance_fix_ch14_win0p7-step0p2_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114046_walk_ins_ch14_win0p7-step0p2_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114052_dance_ins_ch14_win0p7-step0p2_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114059_walk_exe_ch14_win0p7-step0p2_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114104_dance_exe_ch14_win0p7-step0p2_seed811'),
    
    # 711
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114123_walk_fix_ch14_win0p7-step0p2_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114129_dance_fix_ch14_win0p7-step0p2_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114137_walk_ins_ch14_win0p7-step0p2_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114142_dance_ins_ch14_win0p7-step0p2_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114148_walk_exe_ch14_win0p7-step0p2_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114154_dance_exe_ch14_win0p7-step0p2_seed711'),

    # 611
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114213_walk_fix_ch14_win0p7-step0p2_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114219_dance_fix_ch14_win0p7-step0p2_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114230_walk_ins_ch14_win0p7-step0p2_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114236_dance_ins_ch14_win0p7-step0p2_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114244_walk_exe_ch14_win0p7-step0p2_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114249_dance_exe_ch14_win0p7-step0p2_seed611'),
    
    # 511
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114309_walk_fix_ch14_win0p7-step0p2_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114314_dance_fix_ch14_win0p7-step0p2_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114321_walk_ins_ch14_win0p7-step0p2_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114328_dance_ins_ch14_win0p7-step0p2_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114338_walk_exe_ch14_win0p7-step0p2_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114343_dance_exe_ch14_win0p7-step0p2_seed511'),   
    
    # # single_task_sliding_1_0p2
    # # 911
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20260918_124418_walk_ins_ch14_win1-step0p2_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20260918_140725_dance_ins_ch14_win1-step0p2_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20260918_133631_walk_exe_ch14_win1-step0p2_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20260918_142200_dance_exe_ch14_win1-step0p2_seed911'),
    
    # # 811
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114429_walk_ins_ch14_win1-step0p2_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114438_dance_ins_ch14_win1-step0p2_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114446_walk_exe_ch14_win1-step0p2_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114452_dance_exe_ch14_win1-step0p2_seed811'),
    
    # # 711
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114529_walk_ins_ch14_win1-step0p2_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114536_dance_ins_ch14_win1-step0p2_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114545_walk_exe_ch14_win1-step0p2_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114551_dance_exe_ch14_win1-step0p2_seed711'),
    
    # # 611
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114613_walk_ins_ch14_win1-step0p2_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114618_dance_ins_ch14_win1-step0p2_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114625_walk_exe_ch14_win1-step0p2_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114632_dance_exe_ch14_win1-step0p2_seed611'),
    
    # # 511
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114701_walk_ins_ch14_win1-step0p2_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114707_dance_ins_ch14_win1-step0p2_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114713_walk_exe_ch14_win1-step0p2_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114719_dance_exe_ch14_win1-step0p2_seed511'),
]

MODEL_NAMES = [
    # 'EEGMiner',
    # 'SCCNet',
    # 'EEGMinerSCCResidual01',
    'FBLightConvNet',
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
