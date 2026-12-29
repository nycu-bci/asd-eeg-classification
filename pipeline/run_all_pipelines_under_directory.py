from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pipeline.run_pipeline as pipeline_runner


# Recursively scan this directory for config/pipeline_config.json files.
SCAN_ROOT = Path(
    r'/mnt/home/2024/poshiang/ASD_handover/output/single_task_sliding_1_0p2/911/20261228_200607_dance_exe_ch14_win1-step0p2_seed911'
)

MODEL_NAMES = [
    # 'EEGMiner',
    # 'AttentionBaseNet',
    # 'Conformer',
    # 'CTNet',
    # 'EEGITNet',
    'EEGNet',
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
}


def discover_run_roots(scan_root):
    scan_root = Path(scan_root)
    if not scan_root.exists():
        raise ValueError(f'Scan root does not exist: {scan_root}')
    if not scan_root.is_dir():
        raise ValueError(f'Scan root is not a directory: {scan_root}')

    pipeline_configs = sorted(
        scan_root.rglob('config/pipeline_config.json'),
        key=lambda path: str(path),
    )
    run_roots = []
    seen = set()
    for pipeline_config_path in pipeline_configs:
        run_root = pipeline_config_path.parent.parent.resolve()
        if run_root in seen:
            continue
        seen.add(run_root)
        run_roots.append(run_root)

    return run_roots


def configure_pipeline_runner():
    pipeline_runner.RUN_MODEL_INITIALIZER = RUN_MODEL_INITIALIZER
    pipeline_runner.RUN_PILOT = RUN_PILOT
    pipeline_runner.RUN_FULL = RUN_FULL
    pipeline_runner.RUN_TEST = RUN_TEST
    pipeline_runner.RUN_TSNE = RUN_TSNE
    pipeline_runner.OVERWRITE_MODEL_CONFIG = OVERWRITE_MODEL_CONFIG
    pipeline_runner.SKIP_PILOT_IF_FIXED_PARAMS_EXIST = (
        SKIP_PILOT_IF_FIXED_PARAMS_EXIST
    )
    pipeline_runner.STOP_ON_ERROR = STOP_ON_ERROR
    pipeline_runner.MODEL_FIXED_PARAMS = dict(MODEL_FIXED_PARAMS)


def main():
    configure_pipeline_runner()
    run_roots = discover_run_roots(SCAN_ROOT)
    if not run_roots:
        raise ValueError(
            f'No config/pipeline_config.json files were found under: {SCAN_ROOT}'
        )

    print('========== DISCOVERED RUN ROOTS ==========')
    print(f'Scan root: {SCAN_ROOT}')
    print(f'Run roots found: {len(run_roots)}')
    for run_root in run_roots:
        print(f' - {run_root}')

    print('\n========== PIPELINE EXECUTION PLAN ==========')
    print(f'Models: {MODEL_NAMES}')
    print(f'Total model pipelines: {len(run_roots) * len(MODEL_NAMES)}')

    completed = []
    errors = []
    for run_root in run_roots:
        for model_name in MODEL_NAMES:
            try:
                pipeline_runner.run_one_model_pipeline(
                    run_root=run_root,
                    model_name=model_name,
                )
                completed.append({
                    'run_root': str(run_root),
                    'model_name': model_name,
                })
            except Exception as error:
                error_row = {
                    'run_root': str(run_root),
                    'model_name': model_name,
                    'error': repr(error),
                }
                errors.append(error_row)
                print(
                    f"ERROR: run_root={run_root}, model={model_name}: {error}"
                )
                if STOP_ON_ERROR:
                    raise

    print('\n========== PIPELINE SUMMARY ==========')
    print(f'Completed model pipelines: {len(completed)}')
    print(f'Failed model pipelines: {len(errors)}')

    if errors:
        print('\nFailures:')
        for error in errors:
            print(
                f" - {error['run_root']} | {error['model_name']} | "
                f"{error['error']}"
            )
    else:
        print('\nAll discovered pipelines are complete.')

    return {
        'run_roots': run_roots,
        'completed': completed,
        'errors': errors,
    }


if __name__ == '__main__':
    main()
