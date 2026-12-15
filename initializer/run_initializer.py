import sys
import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import SUBJECTS, TASK_GROUPS
from utils.split_plan import create_split_plan


RESULTS_ROOT = Path('/mnt/home/2024/poshiang/ASD_v1/output/single_task_sliding_1_0p2_balanced_fix/single_task_sliding_1_0p2_balanced_fix1')
TASK_GROUP = 'dance_fix'
RUN_NAME = None
SPLIT_CONDITION = 'ordered'
N_SPLITS = 5

DATASET_CONFIG = {
    'dataset_paths': {
        'walk_fix': {
            'Control': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/walk/all/fix/Control',
            'ASD': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/walk/all/fix/ASD',
        },
        'walk_ins': {
            'Control': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/walk/all/ins/Control',
            'ASD': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/walk/all/ins/ASD',
        },
        'walk_exe': {
            'Control': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/walk/all/exe/Control',
            'ASD': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/walk/all/exe/ASD',
        },
        'dance_fix': {
            'Control': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/dance/all/fix/Control',
            'ASD': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/dance/all/fix/ASD',
        },
        'dance_ins': {
            'Control': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/dance/all/ins/Control',
            'ASD': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/dance/all/ins/ASD',
        },
        'dance_exe': {
            'Control': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/dance/all/exe/Control',
            'ASD': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/dance/all/exe/ASD',
        },
    },
    
    # 'dataset_paths': {
    #     'walk_fix': {
    #         'Control': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/walk/confident_sad/fix/Control',
    #         'ASD': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/walk/confident_sad/fix/ASD',
    #     },
    #     'walk_ins': {
    #         'Control': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/walk/confident_sad/ins/Control',
    #         'ASD': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/walk/confident_sad/ins/ASD',
    #     },
    #     'walk_exe': {
    #         'Control': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/walk/confident_sad/exe/Control',
    #         'ASD': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/walk/confident_sad/exe/ASD',
    #     },
    #     'dance_fix': {
    #         'Control': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/dance/solo_duo/fix/Control',
    #         'ASD': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/dance/solo_duo/fix/ASD',
    #     },
    #     'dance_ins': {
    #         'Control': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/dance/solo_duo/ins/Control',
    #         'ASD': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/dance/solo_duo/ins/ASD',
    #     },
    #     'dance_exe': {
    #         'Control': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/dance/solo_duo/exe/Control',
    #         'ASD': '/mnt/home/2024/poshiang/asd_auto_preprocess_pipeline_v6/output/Phase_Datasets_Bandpass_14_Author_Epoch_Matched/Epoching_After_Bandpass_14_Author_Epoch_Matched/channel_layout_14/dance/solo_duo/exe/ASD',
    #     },
    # },
    
    'full_channels': [
        'Fp1',
        'Fp2',
        'F3',
        'Fz',
        'F4',
        'T7',
        'C3',
        'Cz',
        'C4',
        'T8',
        'P3',
        'Pz',
        'P4',
        'PO4',
    ],
    'selected_channels': [
        'Fp1',
        'Fp2',
        'F3',
        'Fz',
        'F4',
        'T7',
        'C3',
        'Cz',
        'C4',
        'T8',
        'P3',
        'Pz',
        'P4',
        'PO4',
    ],
    'full_bands': [
        'delta',
        'theta',
        'alpha',
        'beta',
        'gamma',
    ],
    'selected_bands': [
        'delta',
        'theta',
        'alpha',
        'beta',
        'gamma',
    ],
    'sfreq': 250.0,
    'window_sec': 1.0,
    'step_sec': 1.0,
}

TRAINING_CONFIG = {
    'seed': 511,
    'pilot_epochs': 50,
    'full_epochs': 100,
    'use_weighting': True,
    'asd_weight_multiplier': 1.0,
    'run_permutation_test': False,
    'sampling_config': {
        'strategy': 'one_random_segment_per_trial', # 'subject_task_trial_segment_undersample', None, 'one_random_segment_per_trial'
        'seed': 511,
        'min_trials_per_subject_task': 60,
    },
}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def initialize_run(
    results_root,
    task_group,
    dataset_config,
    subjects,
    split_condition,
    split_plan,
    training_config,
    run_name=None,
    created_at=None,
):
    if task_group not in TASK_GROUPS:
        valid_task_groups = ', '.join(sorted(TASK_GROUPS))
        raise ValueError(f"Unknown task_group '{task_group}'. Valid task groups: {valid_task_groups}")

    task_names = TASK_GROUPS[task_group]
    missing_task_paths = [
        task_name
        for task_name in task_names
        if task_name not in dataset_config['dataset_paths']
    ]
    if missing_task_paths:
        raise ValueError(f'Missing dataset_paths for task_group {task_group}: {missing_task_paths}')

    filtered_dataset_config = deepcopy(dataset_config)
    filtered_dataset_config['dataset_paths'] = {
        task_name: dataset_config['dataset_paths'][task_name]
        for task_name in task_names
    }

    results_root = Path(results_root)
    created_at = created_at or datetime.now().astimezone()
    selected_channels = filtered_dataset_config['selected_channels']
    seed = training_config['seed']

    if run_name is None:
        date_tag = created_at.strftime('%Y%m%d_%H%M%S')
        channel_tag = f'ch{len(selected_channels)}'
        window_sec_tag = f"{filtered_dataset_config['window_sec']:g}".replace('.', 'p')
        step_sec_tag = f"{filtered_dataset_config['step_sec']:g}".replace('.', 'p')
        window_tag = f'win{window_sec_tag}-step{step_sec_tag}'
        run_name = f'{date_tag}_{task_group}_{channel_tag}_{window_tag}_seed{seed}'

    run_root = results_root / run_name
    config_dir = run_root / 'config'
    config_dir.mkdir(parents=True, exist_ok=True)

    pipeline_config = {
        'run': {
            'results_root': str(results_root),
            'created_at': created_at.isoformat(),
            'run_name': run_name,
            'run_root': str(run_root),
            'config_dir': str(config_dir),
        },
        'task': {
            'task_group': task_group,
        },
        'subjects': subjects,
        'split_condition': split_condition,
        'dataset': filtered_dataset_config,
        'split_plan': split_plan,
        'training': training_config,
    }

    pipeline_config_path = config_dir / 'pipeline_config.json'
    write_json(pipeline_config_path, pipeline_config)

    return {
        'results_root': results_root,
        'run_root': run_root,
        'config_dir': config_dir,
        'pipeline_config_path': pipeline_config_path,
        'pipeline_config': pipeline_config,
    }


def main():
    split_plan = create_split_plan(
        subjects=SUBJECTS,
        split_condition=SPLIT_CONDITION,
        n_splits=N_SPLITS,
        seed=TRAINING_CONFIG['seed'],
    )

    result = initialize_run(
        results_root=RESULTS_ROOT,
        task_group=TASK_GROUP,
        dataset_config=DATASET_CONFIG,
        subjects=SUBJECTS,
        split_condition=SPLIT_CONDITION,
        split_plan=split_plan,
        training_config=TRAINING_CONFIG,
        run_name=RUN_NAME,
    )
    print(f"Initialized run root: {result['run_root']}")
    print(f"Pipeline config: {result['pipeline_config_path']}")


if __name__ == '__main__':
    main()
