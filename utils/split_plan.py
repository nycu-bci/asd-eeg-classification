import random


def create_split_plan(subjects, split_condition, n_splits, seed=None):
    if split_condition not in ['ordered', 'random']:
        raise ValueError("split_condition must be 'ordered' or 'random'.")

    if n_splits < 1:
        raise ValueError('n_splits must be at least 1.')

    split_subjects = {}
    for class_name in ['Control', 'ASD']:
        if class_name not in subjects:
            raise ValueError(f"subjects must include '{class_name}'.")

        class_subjects = list(subjects[class_name])
        if split_condition == 'random':
            rng = random.Random(seed)
            rng.shuffle(class_subjects)

        split_subjects[class_name] = class_subjects

    split_plan = {}
    for split_idx in range(n_splits):
        model_id = f'm{split_idx + 1:03d}'
        split_plan[model_id] = {
            'train_subjects': {
                'Control': [],
                'ASD': [],
            },
            'valid_subjects': {
                'Control': [],
                'ASD': [],
            },
            'test_subjects': {
                'Control': [],
                'ASD': [],
            },
        }

        for class_name, class_subjects in split_subjects.items():
            fold_subjects = [
                class_subjects[i::n_splits]
                for i in range(n_splits)
            ]
            test_fold_idx = split_idx
            valid_fold_idx = (split_idx + 1) % n_splits

            split_plan[model_id]['test_subjects'][class_name] = fold_subjects[test_fold_idx]
            split_plan[model_id]['valid_subjects'][class_name] = fold_subjects[valid_fold_idx]
            split_plan[model_id]['train_subjects'][class_name] = [
                subject_id
                for fold_idx, fold in enumerate(fold_subjects)
                if fold_idx not in [test_fold_idx, valid_fold_idx]
                for subject_id in fold
            ]

    return split_plan
