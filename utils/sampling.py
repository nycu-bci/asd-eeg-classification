import random
from collections import defaultdict


DEFAULT_SAMPLING_CONFIG = {
    'strategy': None,
    'seed': 911,
    'min_trials_per_subject_task': 60,
}


def normalize_sampling_config(sampling_config):
    config = dict(DEFAULT_SAMPLING_CONFIG)
    if sampling_config:
        config.update(sampling_config)
    return config


def _trial_key(row):
    return (
        row['subject_id'],
        row['task_name'],
        row.get('condition'),
        row.get('original_trial_index'),
        row.get('exportEpochIndex'),
    )


def _build_sample_rows(segment_samples, segment_table):
    metadata_by_segment_id = {
        row['segment_id']: row
        for row in segment_table
    }

    sample_rows = []
    for sample in segment_samples:
        segment_id = sample['segment_id']
        if segment_id not in metadata_by_segment_id:
            raise ValueError(f'Missing segment metadata for segment_id={segment_id}')
        sample_rows.append((sample, metadata_by_segment_id[segment_id]))
    return sample_rows


def _sample_subject_task_trials(sample_rows, rng, min_trials_per_subject_task):
    trials_by_subject_task = defaultdict(lambda: defaultdict(list))
    for sample, row in sample_rows:
        subject_task_key = (row['subject_id'], row['task_name'])
        trials_by_subject_task[subject_task_key][_trial_key(row)].append((sample, row))

    if not trials_by_subject_task:
        raise ValueError('No subject-task groups found for sampling.')

    trial_counts = {
        subject_task_key: len(trials)
        for subject_task_key, trials in trials_by_subject_task.items()
    }
    target_trials = min(trial_counts.values())
    if target_trials < min_trials_per_subject_task:
        print(
            'Warning: subject_task_trial_segment_undersample target trials per subject-task '
            f'is {target_trials}, below min_trials_per_subject_task={min_trials_per_subject_task}. '
            'Continue with the available minimum trial count.'
        )

    selected_trial_rows = []
    for subject_task_key in sorted(trials_by_subject_task):
        trials = trials_by_subject_task[subject_task_key]
        trial_keys = sorted(trials)
        selected_trial_keys = set(rng.sample(trial_keys, target_trials))
        for trial_key in sorted(selected_trial_keys):
            selected_trial_rows.append((trial_key, trials[trial_key]))

    return selected_trial_rows, trial_counts, target_trials


def _sample_segments_per_trial(selected_trial_rows, rng):
    segment_counts = {
        trial_key: len(rows)
        for trial_key, rows in selected_trial_rows
    }
    if not segment_counts:
        raise ValueError('No selected trials found for segment sampling.')

    target_segments = min(segment_counts.values())
    selected_samples = []
    for trial_key, rows in selected_trial_rows:
        sampled_rows = rng.sample(rows, target_segments)
        selected_samples.extend(sample for sample, _row in sampled_rows)

    selected_samples.sort(key=lambda sample: sample['segment_id'])
    return selected_samples, segment_counts, target_segments


def subject_task_trial_segment_undersample(segment_samples, segment_table, sampling_config):
    config = normalize_sampling_config(sampling_config)
    rng = random.Random(config['seed'])
    sample_rows = _build_sample_rows(segment_samples, segment_table)

    selected_trial_rows, trial_counts, target_trials = _sample_subject_task_trials(
        sample_rows,
        rng,
        config['min_trials_per_subject_task'],
    )
    selected_samples, segment_counts, target_segments = _sample_segments_per_trial(
        selected_trial_rows,
        rng,
    )

    print(
        'Sampling subject_task_trial_segment_undersample: '
        f'before={len(segment_samples)}, after={len(selected_samples)}, '
        f'subject_task_groups={len(trial_counts)}, '
        f'target_trials_per_subject_task={target_trials}, '
        f'target_segments_per_trial={target_segments}'
    )
    return selected_samples


def one_random_segment_per_trial(segment_samples, segment_table, sampling_config):
    """Randomly retain exactly one temporal window from every training trial."""
    config = normalize_sampling_config(sampling_config)
    rng = random.Random(config['seed'])
    sample_rows = _build_sample_rows(segment_samples, segment_table)

    rows_by_trial = defaultdict(list)
    for sample, row in sample_rows:
        rows_by_trial[_trial_key(row)].append((sample, row))
    if not rows_by_trial:
        raise ValueError('No trials found for one_random_segment_per_trial sampling.')

    before_by_task = defaultdict(int)
    after_by_task = defaultdict(int)
    selected_samples = []
    for trial_key in sorted(rows_by_trial):
        rows = rows_by_trial[trial_key]
        for _sample, row in rows:
            before_by_task[row['task_name']] += 1
        selected_sample, selected_row = rng.choice(rows)
        selected_samples.append(selected_sample)
        after_by_task[selected_row['task_name']] += 1

    selected_samples.sort(key=lambda sample: sample['segment_id'])
    print(
        'Sampling one_random_segment_per_trial: '
        f'before={len(segment_samples)}, after={len(selected_samples)}, '
        f'trials={len(rows_by_trial)}, '
        f'before_by_task={dict(sorted(before_by_task.items()))}, '
        f'after_by_task={dict(sorted(after_by_task.items()))}, '
        f'seed={config["seed"]}'
    )
    return selected_samples


def apply_segment_sampling(segment_samples, segment_table, sampling_config=None):
    config = normalize_sampling_config(sampling_config)
    strategy = config.get('strategy')

    if strategy is None:
        return segment_samples
    if strategy == 'subject_task_trial_segment_undersample':
        return subject_task_trial_segment_undersample(segment_samples, segment_table, config)
    if strategy == 'one_random_segment_per_trial':
        return one_random_segment_per_trial(segment_samples, segment_table, config)

    raise ValueError(f"Unknown sampling strategy: {strategy}")
