import sys
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.compare_test_results import (
    METRIC_COLUMNS,
    load_item_context,
    load_item_metrics,
)


RUN_ROOTS = [
    # # single_task_non_sliding_walk_fix
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260917_215411_walk_fix_ch14_win1-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145521_walk_fix_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145658_walk_fix_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145843_walk_fix_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_150026_walk_fix_ch14_win1-step1_seed511'),
    
    # # single_task_non_sliding_dance_fix
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260917_221227_dance_fix_ch14_win1-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145530_dance_fix_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145706_dance_fix_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145850_dance_fix_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_150030_dance_fix_ch14_win1-step1_seed511'),
    
    # # single_task_non_sliding_walk_ins
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260917_221137_walk_ins_ch14_win3-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145612_walk_ins_ch14_win3-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145720_walk_ins_ch14_win3-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145906_walk_ins_ch14_win3-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_150042_walk_ins_ch14_win3-step1_seed511'),
    
    # # single_task_non_sliding_dance_ins
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260917_221243_dance_ins_ch14_win3-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145603_dance_ins_ch14_win3-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145734_dance_ins_ch14_win3-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145913_dance_ins_ch14_win3-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_150046_dance_ins_ch14_win3-step1_seed511'),
    
    # # single_task_non_sliding_walk_exe
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260917_221207_walk_exe_ch14_win4-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145625_walk_exe_ch14_win4-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20261006_105856_walk_exe_ch14_win4-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145928_walk_exe_ch14_win4-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_150100_walk_exe_ch14_win4-step1_seed511'),
    
    # # single_task_non_sliding_dance_exe
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260917_221300_dance_exe_ch14_win4-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145633_dance_exe_ch14_win4-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145800_dance_exe_ch14_win4-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_145933_dance_exe_ch14_win4-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding/20260930_150105_dance_exe_ch14_win4-step1_seed511'),
    
    # # single_task_sliding_0p7_0p2_walk_fix
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20260918_113350_walk_fix_ch14_win0p7-step0p2_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_113218_walk_fix_ch14_win0p7-step0p2_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114123_walk_fix_ch14_win0p7-step0p2_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114213_walk_fix_ch14_win0p7-step0p2_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114309_walk_fix_ch14_win0p7-step0p2_seed511'),
    
    # # single_task_sliding_0p7_0p2_dance_fix
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20260918_180336_dance_fix_ch14_win0p7-step0p2_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114032_dance_fix_ch14_win0p7-step0p2_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114129_dance_fix_ch14_win0p7-step0p2_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114219_dance_fix_ch14_win0p7-step0p2_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114314_dance_fix_ch14_win0p7-step0p2_seed511'),
    
    # # single_task_sliding_0p7_0p2_walk_ins
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20260918_114514_walk_ins_ch14_win0p7-step0p2_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114046_walk_ins_ch14_win0p7-step0p2_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114137_walk_ins_ch14_win0p7-step0p2_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114230_walk_ins_ch14_win0p7-step0p2_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114321_walk_ins_ch14_win0p7-step0p2_seed511'),
    
    # # single_task_sliding_0p7_0p2_dance_ins
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20260918_190732_dance_ins_ch14_win0p7-step0p2_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114052_dance_ins_ch14_win0p7-step0p2_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114142_dance_ins_ch14_win0p7-step0p2_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114236_dance_ins_ch14_win0p7-step0p2_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114328_dance_ins_ch14_win0p7-step0p2_seed511'),
    
    # # single_task_sliding_0p7_0p2_walk_exe
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20260918_144406_walk_exe_ch14_win0p7-step0p2_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114059_walk_exe_ch14_win0p7-step0p2_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114148_walk_exe_ch14_win0p7-step0p2_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114244_walk_exe_ch14_win0p7-step0p2_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114338_walk_exe_ch14_win0p7-step0p2_seed511'),
    
    # # single_task_sliding_0p7_0p2_dance_exe
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20260918_190855_dance_exe_ch14_win0p7-step0p2_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114104_dance_exe_ch14_win0p7-step0p2_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114154_dance_exe_ch14_win0p7-step0p2_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114249_dance_exe_ch14_win0p7-step0p2_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_0p7_0p2/20261001_114343_dance_exe_ch14_win0p7-step0p2_seed511'),
    
    # # single_task_sliding_1_0p2_walk_ins
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20260918_124418_walk_ins_ch14_win1-step0p2_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114429_walk_ins_ch14_win1-step0p2_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114529_walk_ins_ch14_win1-step0p2_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114613_walk_ins_ch14_win1-step0p2_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114701_walk_ins_ch14_win1-step0p2_seed511'),
    
    # # single_task_sliding_1_0p2_dance_ins
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20260918_140725_dance_ins_ch14_win1-step0p2_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114438_dance_ins_ch14_win1-step0p2_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114536_dance_ins_ch14_win1-step0p2_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114618_dance_ins_ch14_win1-step0p2_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114707_dance_ins_ch14_win1-step0p2_seed511'),
    
    # # single_task_sliding_1_0p2_walk_exe
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20260918_133631_walk_exe_ch14_win1-step0p2_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114446_walk_exe_ch14_win1-step0p2_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114545_walk_exe_ch14_win1-step0p2_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114625_walk_exe_ch14_win1-step0p2_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114713_walk_exe_ch14_win1-step0p2_seed511'),
    
    # # single_task_sliding_1_0p2_dance_exe
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20260918_142200_dance_exe_ch14_win1-step0p2_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114452_dance_exe_ch14_win1-step0p2_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114551_dance_exe_ch14_win1-step0p2_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114632_dance_exe_ch14_win1-step0p2_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2/20261001_114719_dance_exe_ch14_win1-step0p2_seed511'),

    # # single_task_non_sliding_only_pld_walk_fix
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20260928_103410_walk_fix_ch14_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_174929_walk_fix_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175111_walk_fix_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175227_walk_fix_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175341_walk_fix_ch14_win1-step1_seed511'),

    # # single_task_non_sliding_only_pld_dance_fix
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20260928_103423_dance_fix_ch14_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_174943_dance_fix_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175117_dance_fix_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175233_dance_fix_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175348_dance_fix_ch14_win1-step1_seed511'),

    # # single_task_non_sliding_only_pld_walk_ins
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20260928_103449_walk_ins_ch14_win3-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175004_walk_ins_ch14_win3-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175130_walk_ins_ch14_win3-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175245_walk_ins_ch14_win3-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175404_walk_ins_ch14_win3-step1_seed511'),

    # # single_task_non_sliding_only_pld_dance_ins
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20260928_103502_dance_ins_ch14_win3-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175011_dance_ins_ch14_win3-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175138_dance_ins_ch14_win3-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175253_dance_ins_ch14_win3-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175410_dance_ins_ch14_win3-step1_seed511'),

    # # single_task_non_sliding_only_pld_walk_exe
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20260928_103517_walk_exe_ch14_win4-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175040_walk_exe_ch14_win4-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175151_walk_exe_ch14_win4-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175308_walk_exe_ch14_win4-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175430_walk_exe_ch14_win4-step1_seed511'),

    # # single_task_non_sliding_only_pld_dance_exe
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20260928_103539_dance_exe_ch14_win4-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175047_dance_exe_ch14_win4-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175158_dance_exe_ch14_win4-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175314_dance_exe_ch14_win4-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_only_pld/20261006_175436_dance_exe_ch14_win4-step1_seed511'),

    # # single_task_non_sliding_balanced_trials_walk_fix
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20260923_221523_walk_fix_ch14_win1-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114326_walk_fix_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114432_walk_fix_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114536_walk_fix_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114635_walk_fix_ch14_win1-step1_seed511'),

    # # single_task_non_sliding_balanced_trials_dance_fix
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20260923_221534_dance_fix_ch14_win1-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114332_dance_fix_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114436_dance_fix_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114541_dance_fix_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114640_dance_fix_ch14_win1-step1_seed511'),

    # # single_task_non_sliding_balanced_trials_walk_ins
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20260923_221548_walk_ins_ch14_win3-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114350_walk_ins_ch14_win3-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114452_walk_ins_ch14_win3-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114556_walk_ins_ch14_win3-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114654_walk_ins_ch14_win3-step1_seed511'),

    # # single_task_non_sliding_balanced_trials_dance_ins
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20260923_221602_dance_ins_ch14_win3-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114356_dance_ins_ch14_win3-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114458_dance_ins_ch14_win3-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114601_dance_ins_ch14_win3-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114659_dance_ins_ch14_win3-step1_seed511'),

    # # single_task_non_sliding_balanced_trials_walk_exe
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20260923_221618_walk_exe_ch14_win4-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114410_walk_exe_ch14_win4-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114511_walk_exe_ch14_win4-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114614_walk_exe_ch14_win4-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114712_walk_exe_ch14_win4-step1_seed511'),

    # # single_task_non_sliding_balanced_trials_dance_exe
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20260923_221626_dance_exe_ch14_win4-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114415_dance_exe_ch14_win4-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114516_dance_exe_ch14_win4-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114619_dance_exe_ch14_win4-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_balanced_trials/20261007_114719_dance_exe_ch14_win4-step1_seed511'),

    # # multi_task_sliding_1_1_walk_all_phases
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20260925_234006_walk_all_phases_ch14_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100619_walk_all_phases_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100726_walk_all_phases_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100842_walk_all_phases_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100944_walk_all_phases_ch14_win1-step1_seed511'),

    # # multi_task_sliding_1_1_dance_all_phases
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20260925_234016_dance_all_phases_ch14_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100627_dance_all_phases_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100733_dance_all_phases_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100852_dance_all_phases_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100949_dance_all_phases_ch14_win1-step1_seed511'),

    # # multi_task_sliding_1_1_fix_both_tasks
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20260926_185514_fix_both_tasks_ch14_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100635_fix_both_tasks_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100740_fix_both_tasks_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100858_fix_both_tasks_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100956_fix_both_tasks_ch14_win1-step1_seed511'),

    # # multi_task_sliding_1_1_ins_both_tasks
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20260926_185525_ins_both_tasks_ch14_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100643_ins_both_tasks_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100744_ins_both_tasks_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100904_ins_both_tasks_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_101002_ins_both_tasks_ch14_win1-step1_seed511'),

    # # multi_task_sliding_1_1_exe_both_tasks
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20260926_185532_exe_both_tasks_ch14_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100654_exe_both_tasks_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100749_exe_both_tasks_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100912_exe_both_tasks_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_101008_exe_both_tasks_ch14_win1-step1_seed511'),

    # # multi_task_sliding_1_1_fix_and_ins_both_tasks
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100601_fix_and_ins_both_tasks_ch14_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100701_fix_and_ins_both_tasks_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100800_fix_and_ins_both_tasks_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100918_fix_and_ins_both_tasks_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_101014_fix_and_ins_both_tasks_ch14_win1-step1_seed511'),

    # # multi_task_sliding_1_1_all_tasks
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20260925_234036_all_tasks_ch14_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100709_all_tasks_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100809_all_tasks_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_100924_all_tasks_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/multi_task_sliding_1_1/20261005_101021_all_tasks_ch14_win1-step1_seed511'),

    # # single_task_non_sliding_weight_2_walk_fix
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20260922_152448_walk_fix_ch14_win1-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_153849_walk_fix_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_153958_walk_fix_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_154141_walk_fix_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_154256_walk_fix_ch14_win1-step1_seed511'),

    # # single_task_non_sliding_weight_2_dance_fix
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20260922_152500_dance_fix_ch14_win1-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_153901_dance_fix_ch14_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_154003_dance_fix_ch14_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_154147_dance_fix_ch14_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_154307_dance_fix_ch14_win1-step1_seed511'),

    # # single_task_non_sliding_weight_2_walk_ins
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20260922_152603_walk_ins_ch14_win3-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_153916_walk_ins_ch14_win3-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_154024_walk_ins_ch14_win3-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_154202_walk_ins_ch14_win3-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_154320_walk_ins_ch14_win3-step1_seed511'),

    # # single_task_non_sliding_weight_2_dance_ins
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20260922_152610_dance_ins_ch14_win3-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_153922_dance_ins_ch14_win3-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_154029_dance_ins_ch14_win3-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_154207_dance_ins_ch14_win3-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_154325_dance_ins_ch14_win3-step1_seed511'),

    # # single_task_non_sliding_weight_2_walk_exe
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20260922_152623_walk_exe_ch14_win4-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_153936_walk_exe_ch14_win4-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_154054_walk_exe_ch14_win4-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_154219_walk_exe_ch14_win4-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_154339_walk_exe_ch14_win4-step1_seed511'),

    # # single_task_non_sliding_weight_2_dance_exe
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20260922_152631_dance_exe_ch14_win4-step0p5_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_153941_dance_exe_ch14_win4-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_154100_dance_exe_ch14_win4-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_154227_dance_exe_ch14_win4-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_weight_2/20261007_154345_dance_exe_ch14_win4-step1_seed511'),

    # # single_task_non_sliding_remove_FP_walk_fix
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_remove_FP/20261014_120059_walk_fix_ch12_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_remove_FP/20261014_120238_walk_fix_ch12_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_remove_FP/20261014_120357_walk_fix_ch12_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_remove_FP/20261014_120530_walk_fix_ch12_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_remove_FP/20261014_120628_walk_fix_ch12_win1-step1_seed511'),

    # # single_task_non_sliding_remove_FP_dance_fix
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_remove_FP/20261014_120127_dance_fix_ch12_win1-step1_seed911'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_remove_FP/20261014_120243_dance_fix_ch12_win1-step1_seed811'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_remove_FP/20261014_120413_dance_fix_ch12_win1-step1_seed711'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_remove_FP/20261014_120535_dance_fix_ch12_win1-step1_seed611'),
    # Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_non_sliding_remove_FP/20261014_120634_dance_fix_ch12_win1-step1_seed511'),

]

OUTPUT_ROOT = Path(r'/mnt/home/2024/poshiang/ASD_v1/analysis_output/multi_seed/single_task_non_sliding/remove_FP_full_bands')
COMPARISON_NAME = 'single_task_non_sliding_remove_FP_dance_fix_seed_comparison'


LEVEL_SHEETS = {
    'segment': 'Segment',
    'trial': 'Trial',
    'subject': 'Subject',
}

SEED_RESULT_COLUMNS = [
    'run_name',
    'seed',
    'model_name',
]

MEAN_STD_CONTEXT_COLUMNS = [
    'model_name',
    'n_seeds',
    'seeds',
]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def format_decimal(value):
    return f'{float(value):g}'.replace('.', 'p')


def build_experiment_key(context, pipeline_config):
    selected_channels = pipeline_config['dataset'].get('selected_channels', [])
    channel_tag = f'ch{len(selected_channels)}'
    window_tag = (
        f"win{format_decimal(context['window_sec'])}-"
        f"step{format_decimal(context['step_sec'])}"
    )
    split_tag = f"split{context['split_condition']}"
    weight_tag = f"weight{format_decimal(context['asd_weight_multiplier'])}"
    return '_'.join([
        str(context['task_group']),
        channel_tag,
        window_tag,
        split_tag,
        weight_tag,
    ])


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


def build_items(run_roots):
    items = []
    for run_root in run_roots:
        run_root = Path(run_root)
        for model_name in discover_model_names(run_root):
            items.append({
                'label': f'{run_root.name}_{model_name}',
                'run_root': run_root,
                'model_name': model_name,
            })
    return items


def load_seed_rows(items):
    rows = []
    item_contexts = []
    run_model_map = {}

    for item in items:
        item_context = load_item_context(item)
        context = item_context['context']
        experiment_key = build_experiment_key(context, item_context['pipeline_config'])
        context['experiment_key'] = experiment_key
        item_contexts.append(item_context)

        run_name = context['run_name']
        run_model_map.setdefault(run_name, set()).add(context['model_name'])

        for row in load_item_metrics(item_context):
            row['experiment_key'] = experiment_key
            rows.append(row)

    return rows, item_contexts, run_model_map


def build_seed_table(metrics_df, level):
    level_df = metrics_df[metrics_df['level'] == level].copy()
    level_df = level_df.sort_values(
        by=['run_name', 'seed', 'model_name'],
        ascending=[True, True, True],
    )
    columns = [
        column
        for column in SEED_RESULT_COLUMNS + METRIC_COLUMNS
        if column in level_df.columns
    ]
    return level_df[columns]


def build_mean_std_table(seed_df):
    summary_rows = []
    for _, group_df in seed_df.groupby(['model_name'], dropna=False):
        row = {
            'model_name': group_df['model_name'].iloc[0],
            'n_seeds': group_df['seed'].nunique(),
            'seeds': ', '.join(str(seed) for seed in sorted(group_df['seed'].unique())),
        }

        for metric in METRIC_COLUMNS:
            if metric not in group_df.columns:
                continue
            row[f'{metric}_mean'] = group_df[metric].mean()
            row[f'{metric}_std'] = group_df[metric].std()

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    if summary_df.empty:
        return summary_df

    summary_df = summary_df.sort_values(
        by=['macro_f1_mean', 'balanced_accuracy_mean', 'balance_gap_mean'],
        ascending=[False, False, True],
    )

    metric_columns = []
    for metric in METRIC_COLUMNS:
        mean_column = f'{metric}_mean'
        std_column = f'{metric}_std'
        if mean_column in summary_df.columns:
            metric_columns.append(mean_column)
        if std_column in summary_df.columns:
            metric_columns.append(std_column)

    columns = [
        column
        for column in MEAN_STD_CONTEXT_COLUMNS + metric_columns
        if column in summary_df.columns
    ]
    return summary_df[columns]


def build_run_check(item_contexts, run_model_map):
    run_contexts = {}
    for item_context in item_contexts:
        context = item_context['context']
        run_name = context['run_name']
        if run_name not in run_contexts:
            run_contexts[run_name] = {
                'run_name': run_name,
                'run_root': str(item_context['run_root']),
                'experiment_key': context['experiment_key'],
                'seed': context['seed'],
                'task_group': context['task_group'],
                'window_sec': context['window_sec'],
                'step_sec': context['step_sec'],
                'split_condition': context['split_condition'],
                'asd_weight_multiplier': context['asd_weight_multiplier'],
                'n_splits': context['n_splits'],
            }

    rows = []
    for run_name in sorted(run_contexts):
        row = dict(run_contexts[run_name])
        rows.append(row)

    return pd.DataFrame(rows)


def save_comparison_config(output_dir, comparison_name, run_roots, item_contexts):
    config = {
        'comparison_name': comparison_name,
        'output_dir': str(output_dir),
        'run_roots': [str(Path(run_root)) for run_root in run_roots],
        'sources': [
            {
                'run_root': str(context['run_root']),
                'model_root': str(context['model_root']),
                'metrics_path': str(context['metrics_path']),
                'pipeline_config_path': str(context['pipeline_config_path']),
                'model_config_path': str(context['model_config_path']),
            }
            for context in item_contexts
        ],
    }
    write_json(output_dir / 'comparison_config.json', config)


def save_seed_comparison(output_dir, metrics_df, run_check_df):
    metrics_path = output_dir / 'seed_comparison_metrics.xlsx'
    with pd.ExcelWriter(metrics_path, engine='openpyxl') as writer:
        for level, sheet_prefix in LEVEL_SHEETS.items():
            seed_table = build_seed_table(metrics_df, level)
            mean_std_table = build_mean_std_table(seed_table)
            seed_table.to_excel(writer, sheet_name=f'{sheet_prefix}_Seed_Results', index=False)
            mean_std_table.to_excel(writer, sheet_name=f'{sheet_prefix}_Mean_Std', index=False)

        run_check_df.to_excel(writer, sheet_name='Run_Check', index=False)
    return metrics_path


def compare_models_across_seeds(run_roots, output_root, comparison_name):
    output_dir = Path(output_root) / comparison_name
    output_dir.mkdir(parents=True, exist_ok=True)

    items = build_items(run_roots)
    rows, item_contexts, run_model_map = load_seed_rows(items)
    metrics_df = pd.DataFrame(rows)
    run_check_df = build_run_check(item_contexts, run_model_map)

    save_comparison_config(output_dir, comparison_name, run_roots, item_contexts)
    metrics_path = save_seed_comparison(output_dir, metrics_df, run_check_df)

    return {
        'output_dir': output_dir,
        'metrics_path': metrics_path,
        'config_path': output_dir / 'comparison_config.json',
    }


def main():
    result = compare_models_across_seeds(
        run_roots=RUN_ROOTS,
        output_root=OUTPUT_ROOT,
        comparison_name=COMPARISON_NAME,
    )
    print(f"Seed comparison complete: {result['output_dir']}")
    print(f"Metrics: {result['metrics_path']}")
    print(f"Config: {result['config_path']}")


if __name__ == '__main__':
    main()
