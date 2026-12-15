import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


CHANNEL_FIRST_MODELS = ['Oh_CNN', 'SzHNN', 'VGCN', 'FreqVGCN', 'ST_DecoupleNet', 'C_CTNet']


def create_segment_dataloader(segment_samples, device, batch_size, model_name, shuffle=False):
    if not segment_samples:
        raise ValueError('segment_samples must not be empty.')
    if any(not isinstance(sample, dict) for sample in segment_samples):
        raise ValueError('create_segment_dataloader expects segment-level dict samples.')

    x = np.stack([sample['x'] for sample in segment_samples])
    y = np.array([sample['y'] for sample in segment_samples])
    segment_ids = np.array([sample['segment_id'] for sample in segment_samples])

    tensor_x = torch.Tensor(x)
    tensor_y = torch.Tensor(y).type(torch.LongTensor)
    tensor_segment_ids = torch.LongTensor(segment_ids)

    tensor_y = F.one_hot(tensor_y, 2).float()

    if model_name not in CHANNEL_FIRST_MODELS:
        tensor_x = tensor_x.unsqueeze(1)

    dataset = TensorDataset(
        tensor_x.to(device),
        tensor_y.to(device),
        tensor_segment_ids.to(device),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

# def to_tensor_balanced_synthesis(segment_samples, device, batch_size, model_name, args):
#     if not getattr(args, 'use_hierarchical_balance', False):
#         return create_segment_dataloader(
#             segment_samples,
#             device,
#             batch_size,
#             model_name,
#             shuffle=True,
#         )
#
#     if any('subject_id' not in sample for sample in segment_samples):
#         raise ValueError(
#             'to_tensor_balanced_synthesis requires subject_id in each segment sample '
#             'when use_hierarchical_balance is enabled.'
#         )
#
#     data_dict = {'0': {}, '1': {}}
#     class_totals = {'0': 0, '1': 0}
#
#     for sample in segment_samples:
#         subject_id = sample['subject_id']
#         class_label = str(int(sample['y']))
#         data_dict[class_label].setdefault(subject_id, [])
#         data_dict[class_label][subject_id].append(torch.Tensor(sample['x']))
#         class_totals[class_label] += 1
#
#     majority_class = '0' if class_totals['0'] >= class_totals['1'] else '1'
#     max_segments_per_majority_subject = max(
#         len(segments)
#         for segments in data_dict[majority_class].values()
#     )
#     final_class_target = len(data_dict[majority_class]) * max_segments_per_majority_subject
#
#     final_x = []
#     final_y = []
#     final_segment_ids = []
#
#     for class_label in ['0', '1']:
#         subjects = data_dict[class_label]
#         num_subjects = len(subjects)
#         if num_subjects == 0:
#             continue
#
#         base_per_subject = final_class_target // num_subjects
#         remainder = final_class_target % num_subjects
#         quota_list = [base_per_subject + 1] * remainder + [base_per_subject] * (num_subjects - remainder)
#         import random
#         random.shuffle(quota_list)
#
#         for (_subject_id, segments), target_per_subject in zip(subjects.items(), quota_list):
#             current_segments = [segment.clone() for segment in segments]
#             num_original = len(current_segments)
#
#             actual_to_keep = min(num_original, target_per_subject)
#             indices = random.sample(range(num_original), actual_to_keep)
#             for idx in indices:
#                 final_x.append(current_segments[idx])
#                 final_y.append(int(class_label))
#                 final_segment_ids.append(-1)
#
#             num_to_synthesize = target_per_subject - actual_to_keep
#             for _ in range(num_to_synthesize):
#                 seed_idx = random.randint(0, num_original - 1)
#                 x_seed = current_segments[seed_idx].clone()
#                 method = random.choices(args.aug_methods, weights=args.aug_probs, k=1)[0]
#
#                 if method == 'noise':
#                     fft_seed = torch.fft.rfft(x_seed, dim=-1)
#                     mag_seed = torch.abs(fft_seed)
#                     phase_seed = torch.angle(fft_seed)
#                     noise_level = mag_seed.std() * args.noise_std
#                     mag_noise = torch.randn_like(mag_seed) * noise_level
#                     mag_new = torch.clamp(mag_seed + mag_noise, min=0.0)
#                     fft_new = torch.polar(mag_new, phase_seed)
#                     x_new = torch.fft.irfft(fft_new, n=x_seed.shape[-1], dim=-1)
#                 elif method == 'shift':
#                     max_shift = int((args.shift_ms / 1000) * args.sfreq)
#                     shift_len = random.randint(-max_shift, max_shift)
#                     if shift_len == 0:
#                         x_new = x_seed
#                     else:
#                         time_dim = x_seed.shape[-1]
#                         if shift_len > 0:
#                             zeros = torch.zeros((*x_seed.shape[:-1], shift_len), device=x_seed.device)
#                             x_new = torch.cat([zeros, x_seed[..., :time_dim - shift_len]], dim=-1)
#                         else:
#                             shift_len = abs(shift_len)
#                             zeros = torch.zeros((*x_seed.shape[:-1], shift_len), device=x_seed.device)
#                             x_new = torch.cat([x_seed[..., shift_len:], zeros], dim=-1)
#                 elif method == 'scale':
#                     low, high = getattr(args, 'scale_range', [0.8, 1.2])
#                     x_new = x_seed * random.uniform(low, high)
#                 elif method == 'mixup':
#                     idx2 = random.randint(0, num_original - 1)
#                     lam = np.random.beta(args.mixup_alpha, args.mixup_alpha)
#                     fft_seed = torch.fft.rfft(x_seed, dim=-1)
#                     fft_target = torch.fft.rfft(current_segments[idx2], dim=-1)
#                     mag_seed = torch.abs(fft_seed)
#                     phase_seed = torch.angle(fft_seed)
#                     mag_target = torch.abs(fft_target)
#                     mixed_mag = lam * mag_seed + (1 - lam) * mag_target
#                     mixed_fft = torch.polar(mixed_mag, phase_seed)
#                     x_new = torch.fft.irfft(mixed_fft, n=x_seed.shape[-1], dim=-1)
#                 else:
#                     x_new = x_seed
#
#                 final_x.append(x_new)
#                 final_y.append(int(class_label))
#                 final_segment_ids.append(-1)
#
#     tensor_x = torch.stack(final_x)
#     if model_name not in CHANNEL_FIRST_MODELS:
#         tensor_x = tensor_x.unsqueeze(1)
#
#     tensor_y = torch.LongTensor(final_y)
#     tensor_y = F.one_hot(tensor_y, num_classes=2).float()
#     tensor_segment_ids = torch.LongTensor(final_segment_ids)
#
#     dataset = TensorDataset(
#         tensor_x.to(device),
#         tensor_y.to(device),
#         tensor_segment_ids.to(device),
#     )
#     return DataLoader(dataset, batch_size=batch_size, shuffle=True)
