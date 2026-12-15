def _validate_non_empty_list(name, values):
    if not isinstance(values, list) or not values:
        raise ValueError(f'{name} must be a non-empty list.')


def select_segment_samples(segment_samples, segment_table, subjects, task_names, conditions):
    _validate_non_empty_list('subjects', subjects)
    _validate_non_empty_list('task_names', task_names)
    _validate_non_empty_list('conditions', conditions)

    subjects = set(subjects)
    task_names = set(task_names)
    conditions = set(conditions)
    sample_by_segment_id = {
        sample['segment_id']: sample
        for sample in segment_samples
    }
    segment_ids = [
        row['segment_id']
        for row in segment_table
        if row['subject_id'] in subjects
        and row['task_name'] in task_names
        and row['condition'] in conditions
    ]
    return [sample_by_segment_id[segment_id] for segment_id in segment_ids]
