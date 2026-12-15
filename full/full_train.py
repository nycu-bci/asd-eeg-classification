import copy
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import pandas as pd
import torch
import torch.nn as nn

from models import *
from utils.dataset import load_training_dataset
from utils.sampling import apply_segment_sampling, normalize_sampling_config
from utils.seed import set_seed
from utils.segment_dataloader import create_segment_dataloader
from utils.segments import select_segment_samples
from utils.training import evaluate_an_epoch, train_an_epoch


mne.set_log_level(verbose=0)


class Full:
    def __init__(
        self,
        model_root,
        model_name,
        split_plan,
        fixed_params,
        dataset_paths,
        task_group,
        full_channels,
        selected_channels,
        full_bands,
        selected_bands,
        window_sec,
        step_sec,
        sfreq,
        seed,
        epochs,
        use_weighting=False,
        asd_weight_multiplier=1.0,
        run_permutation_test=False,
        sampling_config=None,
        args=None,
    ):
        self.args = args

        self.model_root = Path(model_root)
        self.model_name = model_name
        self.split_plan = split_plan
        self.fixed_params = dict(fixed_params)

        self.full_root = self.model_root / 'full'

        self.dataset_paths = dict(dataset_paths)
        self.task_group = task_group
        self.full_channels = list(full_channels)
        self.selected_channels = list(selected_channels)
        self.full_bands = list(full_bands)
        self.selected_bands = list(selected_bands)
        self.n_channels = len(self.selected_channels)

        self.window_sec = window_sec
        self.step_sec = step_sec
        self.sfreq = sfreq
        self.seed = seed
        self.epochs = epochs
        self.use_weighting = use_weighting
        self.asd_weight_multiplier = asd_weight_multiplier
        self.run_permutation_test = run_permutation_test
        self.sampling_config = normalize_sampling_config(sampling_config)

        self.hc_pool = []
        self.asd_pool = []
        self.segment_table = []
        self.dataset_info = {}

    def get_output_prefix(self, model_id):
        return f'{self.model_name}_{model_id}'

    def load_dataset(self):
        dataset, segment_table, dataset_info = load_training_dataset(
            dataset_paths=self.dataset_paths,
            task_group=self.task_group,
            split_plan=self.split_plan,
            full_channels=self.full_channels,
            selected_channels=self.selected_channels,
            full_bands=self.full_bands,
            selected_bands=self.selected_bands,
            window_sec=self.window_sec,
            step_sec=self.step_sec,
            sfreq=self.sfreq,
            run_permutation_test=self.run_permutation_test,
        )

        self.dataset_info = dataset_info
        self.segment_table = segment_table
        self.hc_pool = dataset['Control']
        self.asd_pool = dataset['ASD']

        print(f'Full Loaded Segments: HC={len(self.hc_pool)}, ASD={len(self.asd_pool)}')

    def flatten_subjects(self, subjects):
        if isinstance(subjects, dict):
            flat = []
            for class_name in subjects:
                flat.extend(subjects[class_name])
            return flat
        return list(subjects)

    def get_loader_from_subjects(self, train_subjects, valid_subjects, batch_size, dev):
        train_subjects = self.flatten_subjects(train_subjects)
        valid_subjects = self.flatten_subjects(valid_subjects)

        segment_samples = self.hc_pool + self.asd_pool
        task_names = sorted({row['task_name'] for row in self.segment_table})
        conditions = sorted({row['condition'] for row in self.segment_table})

        train_samples = select_segment_samples(
            segment_samples,
            self.segment_table,
            train_subjects,
            task_names,
            conditions,
        )
        valid_samples = select_segment_samples(
            segment_samples,
            self.segment_table,
            valid_subjects,
            task_names,
            conditions,
        )
        train_samples = apply_segment_sampling(
            train_samples,
            self.segment_table,
            self.sampling_config,
        )

        train_loader = create_segment_dataloader(
            train_samples,
            dev,
            batch_size,
            self.model_name,
            shuffle=True,
        )
        valid_loader = create_segment_dataloader(
            valid_samples,
            dev,
            batch_size,
            self.model_name,
            shuffle=False,
        )
        return train_loader, valid_loader, len(train_samples), len(valid_samples)

    def save_full_config(self, model_id, savepath, split, n_train_segments, n_valid_segments):
        full_config = {
            'model_name': self.model_name,
            'model_id': model_id,
            'fixed_params': self.fixed_params,
            'train_subjects': split['train_subjects'],
            'valid_subjects': split['valid_subjects'],
            'test_subjects': split['test_subjects'],
            'n_train_segments': n_train_segments,
            'n_valid_segments': n_valid_segments,
            'n_channels': self.n_channels,
            'n_times': int(self.sfreq * self.window_sec),
            'sfreq': self.sfreq,
            'epochs': self.epochs,
            'use_weighting': self.use_weighting,
            'asd_weight_multiplier': self.asd_weight_multiplier,
            'run_permutation_test': self.run_permutation_test,
            'sampling_config': self.sampling_config,
        }
        config_path = savepath / f'{self.get_output_prefix(model_id)}_full_config.json'
        with open(config_path, 'w', encoding='utf-8') as file:
            json.dump(full_config, file, indent=2, ensure_ascii=False)

    def save_training_history(self, model_id, savepath, history_rows):
        history_path = savepath / f'{self.get_output_prefix(model_id)}_full_history.xlsx'
        with pd.ExcelWriter(history_path, engine='openpyxl') as writer:
            pd.DataFrame(history_rows).to_excel(writer, sheet_name='history', index=False)

    def create_curve_plots(self, model_id, savepath, history_rows):
        curves_dir = savepath / 'curves'
        curves_dir.mkdir(parents=True, exist_ok=True)

        epochs = [row['epoch'] for row in history_rows]
        train_acc = [row['train_acc'] for row in history_rows]
        valid_acc = [row['valid_acc'] for row in history_rows]
        train_loss = [row['train_loss'] for row in history_rows]
        valid_loss = [row['valid_loss'] for row in history_rows]

        prefix = f'{self.get_output_prefix(model_id)}_full'
        acc_path = curves_dir / f'{prefix}_acc.png'
        loss_path = curves_dir / f'{prefix}_loss.png'

        plt.figure(figsize=(8, 5))
        plt.plot(epochs, train_acc, color='blue', label='train')
        plt.plot(epochs, valid_acc, color='red', label='valid')
        plt.xlabel('epoch')
        plt.ylabel('accuracy')
        plt.title(f'{self.model_name} | {model_id} | Full Accuracy')
        plt.legend()
        plt.tight_layout()
        plt.savefig(acc_path, dpi=150)
        plt.close()

        plt.figure(figsize=(8, 5))
        plt.plot(epochs, train_loss, color='blue', label='train')
        plt.plot(epochs, valid_loss, color='red', label='valid')
        plt.xlabel('epoch')
        plt.ylabel('loss')
        plt.title(f'{self.model_name} | {model_id} | Full Loss')
        plt.legend()
        plt.tight_layout()
        plt.savefig(loss_path, dpi=150)
        plt.close()

        return str(acc_path.relative_to(self.full_root)), str(loss_path.relative_to(self.full_root))

    def build_model(self):
        model_class = getattr(sys.modules[__name__], self.model_name)
        return model_class(self.n_channels, int(self.sfreq * self.window_sec), sfreq=self.sfreq)

    def train_one_model(self, model_id, split, dev):
        lr = self.fixed_params['lr']
        batch_size = self.fixed_params['batch_size']
        savepath = self.full_root / model_id
        savepath.mkdir(parents=True, exist_ok=True)

        train_loader, valid_loader, n_train_segments, n_valid_segments = self.get_loader_from_subjects(
            split['train_subjects'],
            split['valid_subjects'],
            batch_size,
            dev,
        )
        self.save_full_config(model_id, savepath, split, n_train_segments, n_valid_segments)

        all_y = train_loader.dataset.tensors[1]
        class_counts = all_y.sum(dim=0)
        total_samples = class_counts.sum()
        weights = total_samples / (len(class_counts) * class_counts)
        weights[1] *= self.asd_weight_multiplier
        weights = weights.to(dev, dtype=torch.float)

        model = self.build_model()
        model.to(dev)

        if self.model_name == 'BalancedMultiScaleVGCN':
            loss_fn = nn.NLLLoss(weight=weights)
        elif self.use_weighting:
            loss_fn = nn.CrossEntropyLoss(weight=weights)
        else:
            loss_fn = nn.CrossEntropyLoss()

        if self.model_name.startswith('AlanMultiBranch'):
            params = alan_get_model_parms(model, lr=lr, branch_weight=0.6)
            optimizer = torch.optim.Adam(params, lr=lr)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        history_rows = []
        best_valid_acc = -1.0
        best_valid_loss = None
        best_epoch = 0
        best_model_state = copy.deepcopy(model.state_dict())

        for epoch_idx in range(self.epochs):
            train_loss, train_acc = train_an_epoch(
                model,
                train_loader,
                loss_fn,
                optimizer,
                dev,
                self.model_name,
                self.args,
            )
            valid_loss, valid_acc, _ = evaluate_an_epoch(
                model,
                valid_loader,
                loss_fn,
                dev,
                self.model_name,
            )

            is_best = (
                valid_acc > best_valid_acc
                or (
                    valid_acc == best_valid_acc
                    and (best_valid_loss is None or valid_loss < best_valid_loss)
                )
            )
            if is_best:
                best_valid_acc = valid_acc
                best_valid_loss = valid_loss
                best_epoch = epoch_idx + 1
                best_model_state = copy.deepcopy(model.state_dict())

            history_rows.append({
                'epoch': epoch_idx + 1,
                'train_loss': train_loss,
                'train_acc': train_acc,
                'valid_loss': valid_loss,
                'valid_acc': valid_acc,
                'selected_as_best': 'yes' if is_best else 'no',
            })

            if (epoch_idx + 1) % 10 == 0 or epoch_idx == 0:
                print(
                    f"   [{model_id} Epoch {epoch_idx + 1}/{self.epochs}] "
                    f"Train Acc: {train_acc:.4f} | Valid Acc: {valid_acc:.4f}"
                )

        model_path = savepath / f'{self.get_output_prefix(model_id)}_best_model.pth'
        torch.save(best_model_state, model_path)
        self.save_training_history(model_id, savepath, history_rows)
        acc_curve, loss_curve = self.create_curve_plots(model_id, savepath, history_rows)

        return {
            'model_id': model_id,
            'lr': lr,
            'batch_size': batch_size,
            'best_epoch': best_epoch,
            'best_valid_acc': best_valid_acc,
            'best_valid_loss': best_valid_loss,
            'final_train_acc': history_rows[-1]['train_acc'],
            'final_valid_acc': history_rows[-1]['valid_acc'],
            'n_train_segments': n_train_segments,
            'n_valid_segments': n_valid_segments,
            'model_path': str(model_path.relative_to(self.full_root)),
            'acc_curve': acc_curve,
            'loss_curve': loss_curve,
        }

    def save_full_summary(self, summary_rows):
        summary_path = self.full_root / f'{self.model_name}_full_summary.xlsx'
        with pd.ExcelWriter(summary_path, engine='openpyxl') as writer:
            pd.DataFrame(summary_rows).to_excel(writer, sheet_name='summary', index=False)

    def train(self):
        print(f'\nFull Train Stage for {self.model_name} ----------------------')
        set_seed(self.seed)
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.full_root.mkdir(parents=True, exist_ok=True)

        summary_rows = []
        for model_id, split in self.split_plan.items():
            print(f'\nStarting Full Train: {self.model_name} {model_id}')
            summary_rows.append(self.train_one_model(model_id, split, dev))

        self.save_full_summary(summary_rows)
        print(f'\nAll {len(summary_rows)} full train models are finished.')
