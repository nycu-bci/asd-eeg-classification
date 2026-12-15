from .tasks import TASK_NAMES


TASK_GROUPS = {
    'walk_fix': ['walk_fix'],
    'walk_ins': ['walk_ins'],
    'walk_exe': ['walk_exe'],
    'dance_fix': ['dance_fix'],
    'dance_ins': ['dance_ins'],
    'dance_exe': ['dance_exe'],
    'walk_all_phases': ['walk_fix', 'walk_ins', 'walk_exe'],
    'dance_all_phases': ['dance_fix', 'dance_ins', 'dance_exe'],
    'fix_both_tasks': ['walk_fix', 'dance_fix'],
    'ins_both_tasks': ['walk_ins', 'dance_ins'],
    'fix_and_ins_both_tasks': ['walk_fix', 'dance_fix', 'walk_ins', 'dance_ins'],
    'exe_both_tasks': ['walk_exe', 'dance_exe'],
    'all_tasks': TASK_NAMES,
}
