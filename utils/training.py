import numpy as np
import torch


def train_an_epoch(model, data_loader, loss_fn, optimizer, device, model_name, args):
    model.train()
    epoch_loss_list = []
    correct_predictions = 0
    total_samples = 0

    for x_batch, y_batch, _ in data_loader:
        x_batch = x_batch.to(device, dtype=torch.float)
        y_batch = y_batch.to(device, dtype=torch.float)
        optimizer.zero_grad()

        x_final, y_final = x_batch, y_batch

#         if getattr(args, 'use_dynamic_aug', False):
#             num_to_augment = int(x_batch.size(0) * args.expansion_rate)
# 
#             if num_to_augment > 0:
#                 aug_indices = torch.randperm(x_batch.size(0))[:num_to_augment]
#                 x_seeds = x_batch[aug_indices].clone()
#                 y_seeds = y_batch[aug_indices].clone()
#                 id_seeds = id_batch[aug_indices].clone()
# 
#                 method = random.choices(args.aug_methods, weights=args.aug_probs, k=1)[0]
# 
#                 if method == 'noise':
#                     fft_seeds = torch.fft.rfft(x_seeds, dim=-1)
#                     mag_seeds = torch.abs(fft_seeds)
#                     phase_seeds = torch.angle(fft_seeds)
#                     mag_std = mag_seeds.std(dim=-1, keepdim=True)
#                     noise_level = mag_std * args.noise_std
#                     mag_noise = torch.randn_like(mag_seeds) * noise_level
#                     mag_aug = torch.clamp(mag_seeds + mag_noise, min=0.0)
#                     fft_aug = torch.polar(mag_aug, phase_seeds)
#                     x_aug = torch.fft.irfft(fft_aug, n=x_seeds.shape[-1], dim=-1)
#                     y_aug = y_seeds
#                 elif method == 'shift':
#                     shift_limit = int((args.shift_ms / 1000) * args.sfreq)
#                     actual_shift = random.randint(-shift_limit, shift_limit)
#                     time_dim = x_seeds.shape[-1]
# 
#                     if actual_shift == 0:
#                         x_aug = x_seeds
#                     elif actual_shift > 0:
#                         padding = torch.zeros((*x_seeds.shape[:-1], actual_shift), device=x_seeds.device)
#                         x_aug = torch.cat([padding, x_seeds[..., :-actual_shift]], dim=-1)
#                     else:
#                         actual_shift = abs(actual_shift)
#                         padding = torch.zeros((*x_seeds.shape[:-1], actual_shift), device=x_seeds.device)
#                         x_aug = torch.cat([x_seeds[..., actual_shift:], padding], dim=-1)
#                     y_aug = y_seeds
#                 elif method == 'scale':
#                     x_aug = x_seeds * random.uniform(args.scale_range[0], args.scale_range[1])
#                     y_aug = y_seeds
#                 elif method == 'mixup':
#                     mix_idx = get_mixup_indices(y_seeds, id_seeds, all_y, all_ids, args.mixup_mode)
#                     x_target = all_x[mix_idx].to(device, dtype=torch.float)
#                     y_target = all_y[mix_idx].to(device, dtype=torch.float)
#                     lam = np.random.beta(args.mixup_alpha, args.mixup_alpha)
#                     fft_seeds = torch.fft.rfft(x_seeds, dim=-1)
#                     fft_target = torch.fft.rfft(x_target, dim=-1)
#                     mag_seeds, phase_seeds = torch.abs(fft_seeds), torch.angle(fft_seeds)
#                     mag_target = torch.abs(fft_target)
#                     mixed_mag = lam * mag_seeds + (1 - lam) * mag_target
#                     mixed_fft = torch.polar(mixed_mag, phase_seeds)
#                     x_aug = torch.fft.irfft(mixed_fft, n=x_seeds.shape[-1], dim=-1)
#                     y_aug = lam * y_seeds + (1 - lam) * y_target
# 
#                 x_final = torch.cat([x_batch, x_aug], dim=0)
#                 y_final = torch.cat([y_batch, y_aug], dim=0)
#             else:
#                 x_final, y_final = x_batch, y_batch
#         else:
#             x_final, y_final = x_batch, y_batch

        b_output, output = None, None
        if model_name.startswith("AlanMultiBranch"):
            output, b_output = model(x_final)
        else:
            output = model(x_final)

        is_mixup = False
        target = y_final if is_mixup else y_final.argmax(dim=1)

        if model_name.startswith("AlanMultiBranch"):
            loss_fus = loss_fn(output, target)
            loss_tar = loss_fn(b_output[-1], target)
            loss_tfp_sum = sum([loss_fn(b_output[i], target) for i in range(len(b_output) - 1)])
            alpha = 0.6
            loss = (1 - alpha) * loss_fus + alpha * (loss_tar + loss_tfp_sum)
        else:
            loss = loss_fn(output, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss_list.append(loss.item())
        total_samples += y_final.size(0)
        correct_predictions += torch.sum(output.argmax(dim=1) == y_final.argmax(dim=1)).item()

    return np.mean(epoch_loss_list), correct_predictions / total_samples


# def get_mixup_indices(y_batch, id_batch, all_y, all_ids, mode):
#     indices = []
#     y_batch_idx = y_batch.argmax(dim=1).cpu().tolist()
#     all_y_idx = all_y.argmax(dim=1).cpu().numpy()
#     id_batch_list = id_batch.cpu().tolist()
#     all_ids_np = all_ids.cpu().numpy()

#     for i in range(len(y_batch_idx)):
#         if mode == 'subject':
#             possible_indices = np.where(all_ids_np == id_batch_list[i])[0]
#         elif mode == 'class':
#             possible_indices = np.where(all_y_idx == y_batch_idx[i])[0]
#         else:
#             indices.append(random.randint(0, len(all_y_idx) - 1))
#             continue

#         if len(possible_indices) == 0:
#             indices.append(random.randint(0, len(all_y_idx) - 1))
#         else:
#             indices.append(random.choice(possible_indices))

#     return torch.tensor(indices, dtype=torch.long)


def evaluate_an_epoch(model, data_loader, loss_fn, device, model_name):
    predicted_labels = []

    model.eval()
    with torch.no_grad():
        correct_predictions = 0
        total_samples = 0
        epoch_loss_list = []

        for x_batch, y_batch, _ in data_loader:
            x_batch = x_batch.to(device, dtype=torch.float)
            y_batch = y_batch.to(device, dtype=torch.float)

            if model_name == 'MBSzEEGNet':
                output = model(x_batch)
                loss = loss_fn(output, y_batch)
            elif model_name.startswith("AlanMultiBranch"):
                output, b_output = model(x_batch)
                loss_fus = loss_fn(output, y_batch.argmax(dim=1))
                loss_tar = loss_fn(b_output[-1], y_batch.argmax(dim=1))
                loss_tfp_sum = sum([loss_fn(b_output[i], y_batch.argmax(dim=1)) for i in range(len(b_output) - 1)])
                alpha = 0.6
                loss = (1 - alpha) * loss_fus + alpha * (loss_tar + loss_tfp_sum)
            else:
                output = model(x_batch)
                loss = loss_fn(output, y_batch.argmax(dim=1))

            epoch_loss_list.append(loss.item())
            total_samples += y_batch.size(0)
            correct_predictions += torch.sum(output.argmax(dim=1) == y_batch.argmax(dim=1)).item()

            predicted_labels.extend(output.argmax(dim=1).tolist())
    return np.mean(epoch_loss_list), correct_predictions / total_samples, predicted_labels
