import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from full.run_full import run_full
from initializer.model_initializer import initialize_model
from pilot.run_pilot import run_pilot
from test.run_test import run_test


RUN_ROOTS = [
    # # multi_task_sliding_1_1_remove_FP
    # # 911
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110554_all_tasks_ch12_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110554_dance_all_phases_ch12_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110554_exe_both_tasks_ch12_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110554_fix_and_ins_both_tasks_ch12_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110554_fix_both_tasks_ch12_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110554_ins_both_tasks_ch12_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110554_walk_all_phases_ch12_win1-step1_seed911'),

    # # 811
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110608_all_tasks_ch12_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110608_dance_all_phases_ch12_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110608_exe_both_tasks_ch12_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110608_fix_and_ins_both_tasks_ch12_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110608_fix_both_tasks_ch12_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110608_ins_both_tasks_ch12_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110608_walk_all_phases_ch12_win1-step1_seed811'),
    
    # # 711
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110613_all_tasks_ch12_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110613_dance_all_phases_ch12_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110613_exe_both_tasks_ch12_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110613_fix_and_ins_both_tasks_ch12_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110613_fix_both_tasks_ch12_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110613_ins_both_tasks_ch12_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110613_walk_all_phases_ch12_win1-step1_seed711'),
    
    # # 611
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110618_all_tasks_ch12_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110618_dance_all_phases_ch12_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110618_exe_both_tasks_ch12_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110618_fix_and_ins_both_tasks_ch12_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110618_fix_both_tasks_ch12_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110618_ins_both_tasks_ch12_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110618_walk_all_phases_ch12_win1-step1_seed611'),
    
    # # 511
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110624_all_tasks_ch12_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110624_dance_all_phases_ch12_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110624_exe_both_tasks_ch12_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110624_fix_and_ins_both_tasks_ch12_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110624_fix_both_tasks_ch12_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110624_ins_both_tasks_ch12_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_FP/20261015_110624_walk_all_phases_ch12_win1-step1_seed511'),
    
    # # multi_task_sliding_1_1_remove_F
    # # 911
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110706_all_tasks_ch11_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110706_dance_all_phases_ch11_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110706_exe_both_tasks_ch11_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110706_fix_and_ins_both_tasks_ch11_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110706_fix_both_tasks_ch11_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110706_ins_both_tasks_ch11_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110706_walk_all_phases_ch11_win1-step1_seed911'),

    # # 811
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110716_all_tasks_ch11_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110716_dance_all_phases_ch11_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110716_exe_both_tasks_ch11_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110716_fix_and_ins_both_tasks_ch11_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110716_fix_both_tasks_ch11_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110716_ins_both_tasks_ch11_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110716_walk_all_phases_ch11_win1-step1_seed811'),
    
    # # 711
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110721_all_tasks_ch11_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110721_dance_all_phases_ch11_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110721_exe_both_tasks_ch11_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110721_fix_and_ins_both_tasks_ch11_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110721_fix_both_tasks_ch11_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110721_ins_both_tasks_ch11_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110721_walk_all_phases_ch11_win1-step1_seed711'),
    
    # # 611
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110726_all_tasks_ch11_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110726_dance_all_phases_ch11_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110726_exe_both_tasks_ch11_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110726_fix_and_ins_both_tasks_ch11_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110726_fix_both_tasks_ch11_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110726_ins_both_tasks_ch11_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110726_walk_all_phases_ch11_win1-step1_seed611'),
    
    # # 511
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110731_all_tasks_ch11_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110731_dance_all_phases_ch11_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110731_exe_both_tasks_ch11_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110731_fix_and_ins_both_tasks_ch11_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110731_fix_both_tasks_ch11_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110731_ins_both_tasks_ch11_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_F/20261015_110731_walk_all_phases_ch11_win1-step1_seed511'),
    
    # # multi_task_sliding_1_1_remove_C
    # # 911
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222854_all_tasks_ch11_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222854_dance_all_phases_ch11_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222854_exe_both_tasks_ch11_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222854_fix_and_ins_both_tasks_ch11_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222854_fix_both_tasks_ch11_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222854_ins_both_tasks_ch11_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222854_walk_all_phases_ch11_win1-step1_seed911'),

    # # 811
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222859_all_tasks_ch11_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222859_dance_all_phases_ch11_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222859_exe_both_tasks_ch11_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222859_fix_and_ins_both_tasks_ch11_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222859_fix_both_tasks_ch11_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222859_ins_both_tasks_ch11_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222859_walk_all_phases_ch11_win1-step1_seed811'),
    
    # # 711
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222904_all_tasks_ch11_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222904_dance_all_phases_ch11_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222904_exe_both_tasks_ch11_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222904_fix_and_ins_both_tasks_ch11_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222904_fix_both_tasks_ch11_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222904_ins_both_tasks_ch11_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222904_walk_all_phases_ch11_win1-step1_seed711'),
    
    # # 611
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222909_all_tasks_ch11_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222909_dance_all_phases_ch11_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222909_exe_both_tasks_ch11_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222909_fix_and_ins_both_tasks_ch11_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222909_fix_both_tasks_ch11_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222909_ins_both_tasks_ch11_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222909_walk_all_phases_ch11_win1-step1_seed611'),
    
    # # 511
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222915_all_tasks_ch11_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222915_dance_all_phases_ch11_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222915_exe_both_tasks_ch11_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222915_fix_and_ins_both_tasks_ch11_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222915_fix_both_tasks_ch11_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222915_ins_both_tasks_ch11_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_C/20261015_222915_walk_all_phases_ch11_win1-step1_seed511'),
    
    # # multi_task_sliding_1_1_remove_T
    # # 911
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004349_all_tasks_ch12_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004349_dance_all_phases_ch12_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004349_exe_both_tasks_ch12_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004349_fix_and_ins_both_tasks_ch12_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004349_fix_both_tasks_ch12_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004349_ins_both_tasks_ch12_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004349_walk_all_phases_ch12_win1-step1_seed911'),

    # # 811
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004355_all_tasks_ch12_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004355_dance_all_phases_ch12_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004355_exe_both_tasks_ch12_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004355_fix_and_ins_both_tasks_ch12_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004355_fix_both_tasks_ch12_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004355_ins_both_tasks_ch12_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004355_walk_all_phases_ch12_win1-step1_seed811'),
    
    # # 711
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004359_all_tasks_ch12_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004359_dance_all_phases_ch12_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004359_exe_both_tasks_ch12_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004359_fix_and_ins_both_tasks_ch12_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004359_fix_both_tasks_ch12_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004359_ins_both_tasks_ch12_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004359_walk_all_phases_ch12_win1-step1_seed711'),
    
    # # 611
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004404_all_tasks_ch12_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004404_dance_all_phases_ch12_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004404_exe_both_tasks_ch12_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004404_fix_and_ins_both_tasks_ch12_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004404_fix_both_tasks_ch12_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004404_ins_both_tasks_ch12_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004404_walk_all_phases_ch12_win1-step1_seed611'),
    
    # # 511
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004408_all_tasks_ch12_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004408_dance_all_phases_ch12_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004408_exe_both_tasks_ch12_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004408_fix_and_ins_both_tasks_ch12_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004408_fix_both_tasks_ch12_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004408_ins_both_tasks_ch12_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_T/20261016_004408_walk_all_phases_ch12_win1-step1_seed511'),
    
    # # multi_task_sliding_1_1_remove_P
    # # 911
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105350_all_tasks_ch11_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105350_dance_all_phases_ch11_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105350_exe_both_tasks_ch11_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105350_fix_and_ins_both_tasks_ch11_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105350_fix_both_tasks_ch11_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105350_ins_both_tasks_ch11_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105350_walk_all_phases_ch11_win1-step1_seed911'),

    # # 811
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105355_all_tasks_ch11_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105355_dance_all_phases_ch11_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105355_exe_both_tasks_ch11_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105355_fix_and_ins_both_tasks_ch11_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105355_fix_both_tasks_ch11_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105355_ins_both_tasks_ch11_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105355_walk_all_phases_ch11_win1-step1_seed811'),
    
    # # 711
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105407_all_tasks_ch11_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105407_dance_all_phases_ch11_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105407_exe_both_tasks_ch11_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105407_fix_and_ins_both_tasks_ch11_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105407_fix_both_tasks_ch11_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105407_ins_both_tasks_ch11_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105407_walk_all_phases_ch11_win1-step1_seed711'),
    
    # # 611
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105413_all_tasks_ch11_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105413_dance_all_phases_ch11_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105413_exe_both_tasks_ch11_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105413_fix_and_ins_both_tasks_ch11_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105413_fix_both_tasks_ch11_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105413_ins_both_tasks_ch11_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105413_walk_all_phases_ch11_win1-step1_seed611'),
    
    # # 511
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105419_all_tasks_ch11_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105419_dance_all_phases_ch11_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105419_exe_both_tasks_ch11_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105419_fix_and_ins_both_tasks_ch11_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105419_fix_both_tasks_ch11_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105419_ins_both_tasks_ch11_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_P/20261016_105419_walk_all_phases_ch11_win1-step1_seed511'),
    
    # # multi_task_sliding_1_1_remove_PO
    # # 911
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105442_all_tasks_ch13_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105442_dance_all_phases_ch13_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105442_exe_both_tasks_ch13_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105442_fix_and_ins_both_tasks_ch13_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105442_fix_both_tasks_ch13_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105442_ins_both_tasks_ch13_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105442_walk_all_phases_ch13_win1-step1_seed911'),

    # # 811
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105447_all_tasks_ch13_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105447_dance_all_phases_ch13_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105447_exe_both_tasks_ch13_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105447_fix_and_ins_both_tasks_ch13_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105447_fix_both_tasks_ch13_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105447_ins_both_tasks_ch13_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105447_walk_all_phases_ch13_win1-step1_seed811'),
    
    # # 711
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105454_all_tasks_ch13_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105454_dance_all_phases_ch13_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105454_exe_both_tasks_ch13_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105454_fix_and_ins_both_tasks_ch13_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105454_fix_both_tasks_ch13_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105454_ins_both_tasks_ch13_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105454_walk_all_phases_ch13_win1-step1_seed711'),
    
    # # 611
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105500_all_tasks_ch13_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105500_dance_all_phases_ch13_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105500_exe_both_tasks_ch13_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105500_fix_and_ins_both_tasks_ch13_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105500_fix_both_tasks_ch13_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105500_ins_both_tasks_ch13_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105500_walk_all_phases_ch13_win1-step1_seed611'),
    
    # # 511
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105505_all_tasks_ch13_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105505_dance_all_phases_ch13_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105505_exe_both_tasks_ch13_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105505_fix_and_ins_both_tasks_ch13_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105505_fix_both_tasks_ch13_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105505_ins_both_tasks_ch13_win1-step1_seed511'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_PO/20261016_105505_walk_all_phases_ch13_win1-step1_seed511'),
    
    # multi_task_sliding_1_1_remove_delta
    # 911
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122322_all_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122322_dance_all_phases_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122322_exe_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122322_fix_and_ins_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122322_fix_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122322_ins_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122322_walk_all_phases_ch14_win1-step1_seed911'),

    # 811
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122326_all_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122326_dance_all_phases_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122326_exe_both_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122326_fix_and_ins_both_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122326_fix_both_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122326_ins_both_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122326_walk_all_phases_ch14_win1-step1_seed811'),
    
    # 711
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122330_all_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122330_dance_all_phases_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122330_exe_both_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122330_fix_and_ins_both_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122330_fix_both_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122330_ins_both_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122330_walk_all_phases_ch14_win1-step1_seed711'),
    
    # 611
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122335_all_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122335_dance_all_phases_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122335_exe_both_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122335_fix_and_ins_both_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122335_fix_both_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122335_ins_both_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122335_walk_all_phases_ch14_win1-step1_seed611'),
    
    # 511
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122339_all_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122339_dance_all_phases_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122339_exe_both_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122339_fix_and_ins_both_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122339_fix_both_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122339_ins_both_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_delta/20261017_122339_walk_all_phases_ch14_win1-step1_seed511'),
    
    # multi_task_sliding_1_1_remove_theta
    # 911
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122434_all_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122434_dance_all_phases_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122434_exe_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122434_fix_and_ins_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122434_fix_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122434_ins_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122434_walk_all_phases_ch14_win1-step1_seed911'),

    # 811
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122439_all_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122439_dance_all_phases_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122439_exe_both_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122439_fix_and_ins_both_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122439_fix_both_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122439_ins_both_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122439_walk_all_phases_ch14_win1-step1_seed811'),
    
    # 711
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122444_all_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122444_dance_all_phases_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122444_exe_both_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122444_fix_and_ins_both_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122444_fix_both_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122444_ins_both_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122444_walk_all_phases_ch14_win1-step1_seed711'),
    
    # 611
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122448_all_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122448_dance_all_phases_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122448_exe_both_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122448_fix_and_ins_both_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122448_fix_both_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122448_ins_both_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122448_walk_all_phases_ch14_win1-step1_seed611'),
    
    # 511
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122452_all_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122452_dance_all_phases_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122452_exe_both_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122452_fix_and_ins_both_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122452_fix_both_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122452_ins_both_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_theta/20261017_122452_walk_all_phases_ch14_win1-step1_seed511'),
    
    # multi_task_sliding_1_1_remove_alpha
    # 911
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122512_all_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122512_dance_all_phases_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122512_exe_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122512_fix_and_ins_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122512_fix_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122512_ins_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122512_walk_all_phases_ch14_win1-step1_seed911'),

    # 811
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122517_all_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122517_dance_all_phases_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122517_exe_both_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122517_fix_and_ins_both_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122517_fix_both_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122517_ins_both_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122517_walk_all_phases_ch14_win1-step1_seed811'),
    
    # 711
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122522_all_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122522_dance_all_phases_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122522_exe_both_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122522_fix_and_ins_both_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122522_fix_both_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122522_ins_both_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122522_walk_all_phases_ch14_win1-step1_seed711'),
    
    # 611
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122526_all_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122526_dance_all_phases_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122526_exe_both_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122526_fix_and_ins_both_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122526_fix_both_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122526_ins_both_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122526_walk_all_phases_ch14_win1-step1_seed611'),
    
    # 511
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122531_all_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122531_dance_all_phases_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122531_exe_both_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122531_fix_and_ins_both_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122531_fix_both_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122531_ins_both_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_alpha/20261017_122531_walk_all_phases_ch14_win1-step1_seed511'),
    
    # multi_task_sliding_1_1_remove_beta
    # 911
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212359_all_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212359_dance_all_phases_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212359_exe_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212359_fix_and_ins_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212359_fix_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212359_ins_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212359_walk_all_phases_ch14_win1-step1_seed911'),

    # 811
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212403_all_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212403_dance_all_phases_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212403_exe_both_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212403_fix_and_ins_both_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212403_fix_both_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212403_ins_both_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212403_walk_all_phases_ch14_win1-step1_seed811'),
    
    # 711
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212410_all_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212410_dance_all_phases_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212410_exe_both_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212410_fix_and_ins_both_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212410_fix_both_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212410_ins_both_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212410_walk_all_phases_ch14_win1-step1_seed711'),
    
    # 611
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212416_all_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212416_dance_all_phases_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212416_exe_both_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212416_fix_and_ins_both_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212416_fix_both_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212416_ins_both_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212416_walk_all_phases_ch14_win1-step1_seed611'),
    
    # 511
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212421_all_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212421_dance_all_phases_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212421_exe_both_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212421_fix_and_ins_both_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212421_fix_both_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212421_ins_both_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_beta/20261017_212421_walk_all_phases_ch14_win1-step1_seed511'),
    
    # multi_task_sliding_1_1_remove_gamma
    # 911
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212441_all_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212441_dance_all_phases_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212441_exe_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212441_fix_and_ins_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212441_fix_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212441_ins_both_tasks_ch14_win1-step1_seed911'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212441_walk_all_phases_ch14_win1-step1_seed911'),

    # 811
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212447_all_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212447_dance_all_phases_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212447_exe_both_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212447_fix_and_ins_both_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212447_fix_both_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212447_ins_both_tasks_ch14_win1-step1_seed811'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212447_walk_all_phases_ch14_win1-step1_seed811'),
    
    # 711
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212452_all_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212452_dance_all_phases_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212452_exe_both_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212452_fix_and_ins_both_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212452_fix_both_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212452_ins_both_tasks_ch14_win1-step1_seed711'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212452_walk_all_phases_ch14_win1-step1_seed711'),
    
    # 611
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212457_all_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212457_dance_all_phases_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212457_exe_both_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212457_fix_and_ins_both_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212457_fix_both_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212457_ins_both_tasks_ch14_win1-step1_seed611'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212457_walk_all_phases_ch14_win1-step1_seed611'),
    
    # 511
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212502_all_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212502_dance_all_phases_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212502_exe_both_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212502_fix_and_ins_both_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212502_fix_both_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212502_ins_both_tasks_ch14_win1-step1_seed511'),
    Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1_remove_gamma/20261017_212502_walk_all_phases_ch14_win1-step1_seed511'),

]

MODEL_NAMES = [
    # 'AttentionBaseNet',
    # 'BDTCN',
    # 'Conformer',
    # 'CTNet',
    # 'EEGITNet',
    # 'EEGMiner',
    'EEGMinerSCCResidual01',
    # 'EEGNet',
    # 'EEGNeX',
    # 'EEGTCNet',
    # 'FBCNet',
    # 'FBLightConvNet',
    # 'MBSzEEGNet',
    # 'MSVTNet',
    # 'Oh_CNN',
    # 'SCCNet',
    # 'ShallowConvNet',
]

RUN_MODEL_INITIALIZER = True
RUN_PILOT = True
RUN_FULL = True
RUN_TEST = True
RUN_TSNE = True

OVERWRITE_MODEL_CONFIG = True
SKIP_PILOT_IF_FIXED_PARAMS_EXIST = True
STOP_ON_ERROR = True

MODEL_FIXED_PARAMS = {
    'AttentionBaseNet': {'lr': 0.005, 'batch_size': 32},
    'BDTCN': {'lr': 0.005, 'batch_size': 16},
    'Conformer': {'lr': 0.0005, 'batch_size': 32},
    'CTNet': {'lr': 0.005, 'batch_size': 16},
    'EEGITNet': {'lr': 0.005, 'batch_size': 16},
    'EEGMiner': {'lr': 0.0005, 'batch_size': 16},
    'EEGMinerSCCResidual01': {'lr': 0.005, 'batch_size': 16},
    'EEGNet': {'lr': 0.005, 'batch_size': 32},
    'EEGNeX': {'lr': 0.005, 'batch_size': 16},
    'EEGTCNet': {'lr': 0.005, 'batch_size': 16},
    'FBCNet': {'lr': 0.005, 'batch_size': 16},
    'FBLightConvNet': {'lr': 0.005, 'batch_size': 32},
    'MBSzEEGNet': {'lr': 0.001, 'batch_size': 16},
    'MSVTNet': {'lr': 0.001, 'batch_size': 16},
    'Oh_CNN': {'lr': 0.0005, 'batch_size': 16},
    'SCCNet': {'lr': 0.001, 'batch_size': 16},
    'ShallowConvNet': {'lr': 0.0005, 'batch_size': 16},
    # 'SCCNet': None,
}


def load_json(path):
    with open(path, 'r', encoding='utf-8') as file:
        return json.load(file)


def get_model_config_path(run_root, model_name):
    return Path(run_root) / model_name / 'config' / 'model_config.json'


def get_fixed_params(run_root, model_name):
    model_config_path = get_model_config_path(run_root, model_name)
    if not model_config_path.exists():
        return None
    return load_json(model_config_path).get('fixed_params')


def maybe_initialize_model(run_root, model_name):
    model_config_path = get_model_config_path(run_root, model_name)
    if model_config_path.exists() and not OVERWRITE_MODEL_CONFIG:
        print(f'   model config exists, skip initializer: {model_config_path}')
        return

    fixed_params = MODEL_FIXED_PARAMS.get(model_name)
    result = initialize_model(
        run_root=run_root,
        model_name=model_name,
        fixed_params=fixed_params,
    )
    print(f"   initialized model: {result['model_root']}")


def maybe_run_pilot(run_root, model_name):
    fixed_params = get_fixed_params(run_root, model_name)
    if fixed_params is not None and SKIP_PILOT_IF_FIXED_PARAMS_EXIST:
        print(f'   fixed_params already exist, skip pilot: {fixed_params}')
        return

    result = run_pilot(run_root=run_root, model_name=model_name)
    print(f"   pilot complete: fixed_params={result['fixed_params']}")


def run_one_model_pipeline(run_root, model_name):
    print(f'\n========== RUN: {run_root}')
    print(f'========== MODEL: {model_name}')

    if RUN_MODEL_INITIALIZER:
        print('--- model initializer')
        maybe_initialize_model(run_root, model_name)

    if RUN_PILOT:
        print('--- pilot')
        maybe_run_pilot(run_root, model_name)

    if RUN_FULL:
        print('--- full')
        result = run_full(run_root=run_root, model_name=model_name)
        print(f"   full complete: {result['full_root']}")

    if RUN_TEST:
        print('--- test')
        result = run_test(run_root=run_root, model_name=model_name, run_tsne=RUN_TSNE)
        print(f"   test complete: {result['test_root']}")


def main():
    errors = []
    for run_root in RUN_ROOTS:
        for model_name in MODEL_NAMES:
            try:
                run_one_model_pipeline(Path(run_root), model_name)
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
        print('\nAll selected pipelines are complete.')


if __name__ == '__main__':
    main()
