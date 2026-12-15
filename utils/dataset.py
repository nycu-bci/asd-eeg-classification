from pathlib import Path

import mne
import numpy as np


PHASE_MAPPING_FIELDS = [
    'sourceTrialIndex',
    'exportEpochIndex',
    'condition',
    'task',
    'phase',
]


BAND_RANGES = {
    'delta': (1, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 40),
}


def _to_python_value(value):
    if hasattr(value, 'item') and getattr(value, 'shape', None) == ():
        value = value.item()
    if isinstance(value, np.generic):
        return value.item()
    return value


def load_phase_dataset_mapping(file_path):
    try:
        import scipy.io as sio
    except ImportError as error:
        raise ImportError(
            'scipy is required to read phaseDatasetMapping from EEGLAB .set files.'
        ) from error

    try:
        mat = sio.loadmat(file_path, squeeze_me=True, struct_as_record=False)
    except Exception as error:
        raise ValueError(f'Failed to read phaseDatasetMapping from {file_path}: {error}') from error

    etc = mat.get('etc')
    mapping = getattr(etc, 'phaseDatasetMapping', None)
    if mapping is None:
        raise ValueError(f'Missing etc.phaseDatasetMapping in {file_path}')

    row_count = 0
    field_values = {}
    for field in PHASE_MAPPING_FIELDS:
        if not hasattr(mapping, field):
            raise ValueError(f'Missing phaseDatasetMapping.{field} in {file_path}')
        value = getattr(mapping, field)
        values = np.atleast_1d(value)
        field_values[field] = values
        if values.size > row_count:
            row_count = values.size

    rows = []
    for row_idx in range(row_count):
        row = {}
        for field, values in field_values.items():
            value = values[row_idx] if values.size > 1 else values[0]
            row[field] = _to_python_value(value)
        if 'sourceTrialIndex' in row:
            row['original_trial_index'] = row['sourceTrialIndex']
        rows.append(row)
    return rows


def parse_task_name(task_name):
    parts = task_name.split('_')
    if len(parts) < 2:
        raise ValueError(f"task_name must look like '<movement>_<phase>', got: {task_name}")
    movement = parts[0]
    phase = '_'.join(parts[1:])
    return movement, phase


def collect_split_subjects(split_plan):
    subjects = {
        'Control': set(),
        'ASD': set(),
    }
    for split in split_plan.values():
        for role in ['train_subjects', 'valid_subjects', 'test_subjects']:
            role_subjects = split.get(role, {})
            if isinstance(role_subjects, dict):
                for class_name in subjects:
                    subjects[class_name].update(role_subjects.get(class_name, []))
            else:
                raise ValueError(
                    f"split_plan role '{role}' must be a dict with Control/ASD keys."
                )
    return subjects


def remove_unselected_bands(data, sfreq, full_bands, selected_bands):
    """Remove bands absent from selected_bands while preserving data shape."""
    unknown_bands = (set(full_bands) | set(selected_bands)) - set(BAND_RANGES)
    if unknown_bands:
        raise ValueError(
            f'Unknown frequency bands: {sorted(unknown_bands)}. '
            f'Valid bands: {sorted(BAND_RANGES)}'
        )

    missing_from_full = set(selected_bands) - set(full_bands)
    if missing_from_full:
        raise ValueError(
            f'selected_bands contains bands absent from full_bands: '
            f'{sorted(missing_from_full)}'
        )

    filtered_data = data.copy()
    removed_bands = [band for band in full_bands if band not in selected_bands]

    for band in removed_bands:
        low_freq, high_freq = BAND_RANGES[band]
        filtered_data = mne.filter.filter_data(
            filtered_data,
            sfreq=sfreq,
            l_freq=high_freq,
            h_freq=low_freq,
            method='iir',
            iir_params={
                'order': 4,
                'ftype': 'butter',
            },
            verbose=False,
        )

    return filtered_data


def load_class_task_segments(
    class_name,
    class_path,
    task_name,
    needed_subjects,
    full_channels,
    selected_channels,
    full_bands,
    selected_bands,
    window_sec,
    step_sec,
    sfreq,
    segment_counter,
    run_permutation_test=False,
):
    class_id = 0 if class_name == 'Control' else 1
    class_path = Path(class_path)
    movement, phase = parse_task_name(task_name)
    segment_samples = []
    segment_metadata_rows = []
    loaded_subjects = set()

    print(f"📂 Loading {class_name} {task_name} dataset from: {class_path}")

    subject_files = sorted(list(class_path.glob('*.set')))
    if not subject_files:
        print(f"⚠️ No .set files found in {class_path}")
        return segment_samples, segment_metadata_rows, loaded_subjects, segment_counter

    win_size = int(window_sec * sfreq)
    step_size = int(step_sec * sfreq)
    if win_size <= 0 or step_size <= 0:
        raise ValueError('window_sec and step_sec must produce positive sample sizes.')

    reversed_control = {2, 7}
    reversed_asd = {1, 3}

    for file_path in subject_files:
        subject_id = file_path.stem
        if subject_id not in needed_subjects:
            continue

        epochs = mne.read_epochs_eeglab(file_path, verbose=False)
        raw_ch_names = epochs.ch_names

        if list(raw_ch_names) != list(full_channels):
            raise ValueError(f"{subject_id}: Full channel list differs from configured full_channels.")

        missing_selected_channels = [
            channel
            for channel in selected_channels
            if channel not in raw_ch_names
        ]
        if missing_selected_channels:
            raise ValueError(
                f"{subject_id}: Missing selected channels: {missing_selected_channels}"
            )

        phase_mapping_rows = load_phase_dataset_mapping(file_path)
        if len(phase_mapping_rows) != len(epochs):
            raise ValueError(
                f"{subject_id}: phaseDatasetMapping rows ({len(phase_mapping_rows)}) "
                f"do not match epochs ({len(epochs)})."
            )
        epochs.pick(selected_channels)
        raw_data = epochs.get_data()
        raw_data = remove_unselected_bands(
            data=raw_data,
            sfreq=sfreq,
            full_bands=full_bands,
            selected_bands=selected_bands,
        )

        if run_permutation_test:
            group_prefix = subject_id[0].upper()
            try:
                subject_number = int(''.join(filter(str.isdigit, subject_id)))
            except ValueError:
                subject_number = -1

            is_reverse = False
            if group_prefix == 'P' and subject_number in reversed_asd:
                is_reverse = True
            elif group_prefix == 'S' and subject_number in reversed_control:
                is_reverse = True
            assigned_id = (1 - class_id) if is_reverse else class_id
        else:
            assigned_id = class_id

        loaded_subjects.add(subject_id)
        for trial_idx in range(raw_data.shape[0]):
            single_trial = raw_data[trial_idx, :, :]
            total_len = single_trial.shape[1]
            trial_mapping = phase_mapping_rows[trial_idx]

            segment_index = 0
            for start in range(0, total_len, step_size):
                end = start + win_size
                segment = single_trial[:, start:end].copy()
                if segment.shape[1] < win_size:
                    continue

                segment_counter += 1
                segment_id = segment_counter
                x = (segment - segment.mean()) / (segment.std() + 1e-6)

                segment_samples.append({
                    'segment_id': segment_id,
                    'x': x,
                    'y': assigned_id,
                })
                segment_metadata_rows.append({
                    'segment_id': segment_id,
                    'subject_id': subject_id,
                    'class_name': class_name,
                    'y': assigned_id,
                    'task_name': task_name,
                    'movement': movement,
                    'phase': phase,
                    'trial_index': trial_idx,
                    'original_trial_index': trial_mapping.get('original_trial_index'),
                    'sourceTrialIndex': trial_mapping.get('sourceTrialIndex'),
                    'exportEpochIndex': trial_mapping.get('exportEpochIndex'),
                    'condition': trial_mapping.get('condition'),
                    'segment_index': segment_index,
                    'start_sample': start,
                    'end_sample': end,
                    'start_time_sec': start / sfreq,
                    'end_time_sec': end / sfreq,
                    'source_file': str(file_path),
                })
                segment_index += 1

    return segment_samples, segment_metadata_rows, loaded_subjects, segment_counter


def load_training_dataset(
    dataset_paths,
    task_group,
    split_plan,
    full_channels,
    selected_channels,
    full_bands,
    selected_bands,
    window_sec,
    step_sec,
    sfreq,
    run_permutation_test=False,
):
    needed_subjects = collect_split_subjects(split_plan)
    dataset = {
        'Control': [],
        'ASD': [],
    }
    segment_table = []
    segment_counter = 0
    loaded_subjects = {
        'Control': set(),
        'ASD': set(),
    }

    for task_name, class_paths in dataset_paths.items():
        for class_name in ['Control', 'ASD']:
            segment_samples, segment_metadata_rows, class_loaded_subjects, segment_counter = load_class_task_segments(
                class_name=class_name,
                class_path=class_paths[class_name],
                task_name=task_name,
                needed_subjects=needed_subjects[class_name],
                full_channels=full_channels,
                selected_channels=selected_channels,
                full_bands=full_bands,
                selected_bands=selected_bands,
                window_sec=window_sec,
                step_sec=step_sec,
                sfreq=sfreq,
                segment_counter=segment_counter,
                run_permutation_test=run_permutation_test,
            )
            dataset[class_name].extend(segment_samples)
            segment_table.extend(segment_metadata_rows)
            loaded_subjects[class_name].update(class_loaded_subjects)

    missing_subjects = {
        class_name: sorted(needed_subjects[class_name] - loaded_subjects[class_name])
        for class_name in ['Control', 'ASD']
    }

    segments_by_task = {}
    segments_by_subject = {
        'Control': {},
        'ASD': {},
    }
    for row in segment_table:
        task_name = row['task_name']
        class_name = row['class_name']
        subject_id = row['subject_id']
        segments_by_task.setdefault(task_name, {'Control': 0, 'ASD': 0})
        segments_by_task[task_name][class_name] += 1
        segments_by_subject[class_name][subject_id] = segments_by_subject[class_name].get(subject_id, 0) + 1

    n_segments = {
        'Control': len(dataset['Control']),
        'ASD': len(dataset['ASD']),
    }
    n_segments['total'] = n_segments['Control'] + n_segments['ASD']

    data_shape = None
    first_row = (dataset['Control'] + dataset['ASD'])[0] if n_segments['total'] else None
    if first_row is not None:
        data_shape = {
            'n_channels': int(first_row['x'].shape[0]),
            'n_times': int(first_row['x'].shape[1]),
        }

    dataset_info = {
        'task_group': task_group,
        'tasks': list(dataset_paths.keys()),
        'classes': ['Control', 'ASD'],
        'n_subjects': {
            class_name: len(loaded_subjects[class_name])
            for class_name in ['Control', 'ASD']
        },
        'subjects': {
            class_name: sorted(loaded_subjects[class_name])
            for class_name in ['Control', 'ASD']
        },
        'n_segments': n_segments,
        'segments_by_task': segments_by_task,
        'segments_by_subject': segments_by_subject,
        'missing_subjects': missing_subjects,
        'data_shape': data_shape,
        'channels': {
            'full_channels': list(full_channels),
            'selected_channels': list(selected_channels),
        },
        'bands': {
            'full_bands': list(full_bands),
            'selected_bands': list(selected_bands),
        },
        'segment': {
            'window_sec': window_sec,
            'step_sec': step_sec,
            'sfreq': sfreq,
        },
    }

    if missing_subjects['Control'] or missing_subjects['ASD']:
        print(f"⚠️ Missing subjects in loaded dataset: {missing_subjects}")

    print(
        f"✅ Loaded training dataset: "
        f"Control={n_segments['Control']} segments, "
        f"ASD={n_segments['ASD']} segments"
    )

    return dataset, segment_table, dataset_info
