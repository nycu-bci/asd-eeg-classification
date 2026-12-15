import mne
import matplotlib.pyplot as plt
import sys
import json
import torch.nn as nn
import pandas as pd
from pathlib import Path
import torch

from models import *

from utils.dataset import load_training_dataset
from utils.sampling import apply_segment_sampling, normalize_sampling_config
from utils.seed import set_seed
from utils.segment_dataloader import create_segment_dataloader
from utils.segments import select_segment_samples
from utils.training import evaluate_an_epoch, train_an_epoch

mne.set_log_level(verbose=0)

class Pilot:
    def __init__(
        self,
        model_root,
        model_name,
        split_plan,
        search_space,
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
        self.search_space = search_space

        self.pilot_root = self.model_root / 'pilot'
        self.train_config_path = self.model_root / 'train_config.json'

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

    def format_lr(self, lr):
        return f'{lr:g}'.replace('e-0', 'e-').replace('e+0', 'e')

    def get_output_prefix(self, model_id):
        return f'{self.model_name}_{model_id}'

    def save_pilot_config(self):
        self.pilot_root.mkdir(parents=True, exist_ok=True)
        pilot_config = {
            'model_name': self.model_name,
            'search_space': self.search_space,
            'use_weighting': self.use_weighting,
            'asd_weight_multiplier': self.asd_weight_multiplier,
            'sampling_config': self.sampling_config,
        }
        path = self.pilot_root / f'{self.model_name}_pilot_config.json'
        with open(path, 'w', encoding='utf-8') as file:
            json.dump(pilot_config, file, indent=2, ensure_ascii=False)

    def save_search_config(self, model_id, savepath, split):
        search_config = {
            'model_name': self.model_name,
            'model_id': model_id,
            'train_subjects': split['train_subjects'],
            'valid_subjects': split['valid_subjects'],
        }
        config_path = savepath / f'{self.get_output_prefix(model_id)}_search_config.json'
        with open(config_path, 'w', encoding='utf-8') as file:
            json.dump(search_config, file, indent=2, ensure_ascii=False)

    def save_training_history(self, model_id, savepath, summary_rows, history_by_sheet):
        history_path = savepath / f'{self.get_output_prefix(model_id)}_training_history.xlsx'
        summary_df = pd.DataFrame(summary_rows)
        if not summary_df.empty:
            summary_df = summary_df.sort_values(
                by=['selected_in_this_model', 'top3_valid_acc_mean', 'top3_valid_loss_mean'],
                ascending=[False, False, True],
            )

        with pd.ExcelWriter(history_path, engine='openpyxl') as writer:
            summary_df.to_excel(writer, sheet_name='summary', index=False)
            for sheet_name, rows in history_by_sheet.items():
                pd.DataFrame(rows).to_excel(writer, sheet_name=sheet_name, index=False)

    def save_selected_params(self, model_id, savepath, selected_row):
        selected = {
            'model_name': self.model_name,
            'model_id': model_id,
            'selected_combo_id': selected_row['combo_id'],
            'selected_sheet': selected_row['sheet_name'],
            'lr': selected_row['lr'],
            'batch_size': selected_row['batch_size'],
            'top3_valid_acc_mean': selected_row['top3_valid_acc_mean'],
            'top3_valid_loss_mean': selected_row['top3_valid_loss_mean'],
        }
        selected_path = savepath / f'{self.get_output_prefix(model_id)}_selected_params.json'
        with open(selected_path, 'w', encoding='utf-8') as file:
            json.dump(selected, file, indent=2, ensure_ascii=False)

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

        print(f'📊 Pilot Loaded Segments: HC={len(self.hc_pool)}, ASD={len(self.asd_pool)}')

    def get_loader_from_subjects(self, train_subjects, valid_subjects, model_name, batch_size, dev):
        train_subjects = self.flatten_subjects(train_subjects)
        valid_subjects = self.flatten_subjects(valid_subjects)

        segment_samples = self.hc_pool + self.asd_pool
        task_names = sorted({row['task_name'] for row in self.segment_table})
        conditions = sorted({row['condition'] for row in self.segment_table})
        x_train_list = select_segment_samples(
            segment_samples,
            self.segment_table,
            train_subjects,
            task_names,
            conditions,
        )
        x_valid_list = select_segment_samples(
            segment_samples,
            self.segment_table,
            valid_subjects,
            task_names,
            conditions,
        )
        x_train_list = apply_segment_sampling(
            x_train_list,
            self.segment_table,
            self.sampling_config,
        )

        train_loader = create_segment_dataloader(x_train_list, dev, batch_size, model_name, shuffle=True)
        valid_loader = create_segment_dataloader(x_valid_list, dev, batch_size, model_name, shuffle=False)
        return train_loader, valid_loader

    def flatten_subjects(self, subjects):
        if isinstance(subjects, dict):
            flat = []
            for class_name in subjects:
                flat.extend(subjects[class_name])
            return flat
        return list(subjects)

    def get_top3_metrics(self, history_rows):
        top_rows = sorted(history_rows, key=lambda row: row['valid_acc'], reverse=True)[:3]
        valid_acc_values = [row['valid_acc'] for row in top_rows]
        valid_loss_values = [row['valid_loss'] for row in top_rows]
        return {
            'top3_valid_acc_mean': sum(valid_acc_values) / len(valid_acc_values),
            'top3_valid_loss_mean': sum(valid_loss_values) / len(valid_loss_values),
        }

    def create_curve_plots(self, model_id, combo_id, lr, batch_size, savepath, sheet_name, history_rows):
        curves_dir = savepath / 'curves'
        curves_dir.mkdir(parents=True, exist_ok=True)

        epochs = [row['epoch'] for row in history_rows]
        train_acc = [row['train_acc'] for row in history_rows]
        valid_acc = [row['valid_acc'] for row in history_rows]
        train_loss = [row['train_loss'] for row in history_rows]
        valid_loss = [row['valid_loss'] for row in history_rows]

        prefix = f'{self.model_name}_{model_id}_{combo_id}_lr{self.format_lr(lr)}_bs{batch_size}'
        acc_path = curves_dir / f'{prefix}_acc.png'
        loss_path = curves_dir / f'{prefix}_loss.png'

        plt.figure(figsize=(8, 5))
        plt.plot(epochs, train_acc, color='blue', label='train')
        plt.plot(epochs, valid_acc, color='red', label='valid')
        plt.xlabel('epoch')
        plt.ylabel('accuracy')
        plt.title(f'{self.model_name} | {model_id} | {combo_id} | lr={lr} | batch_size={batch_size} | Accuracy')
        plt.legend()
        plt.tight_layout()
        plt.savefig(acc_path, dpi=150)
        plt.close()

        plt.figure(figsize=(8, 5))
        plt.plot(epochs, train_loss, color='blue', label='train')
        plt.plot(epochs, valid_loss, color='red', label='valid')
        plt.xlabel('epoch')
        plt.ylabel('loss')
        plt.title(f'{self.model_name} | {model_id} | {combo_id} | lr={lr} | batch_size={batch_size} | Loss')
        plt.legend()
        plt.tight_layout()
        plt.savefig(loss_path, dpi=150)
        plt.close()

        return str(acc_path.relative_to(savepath)), str(loss_path.relative_to(savepath))

    def train_one_model(self, model_id, split, dev):
        savepath = self.pilot_root / model_id
        savepath.mkdir(parents=True, exist_ok=True)
        self.save_search_config(model_id, savepath, split)

        summary_rows = []
        history_by_sheet = {}
        combo_index = 0

        for lr in self.search_space['lr']:
            for batch_size in self.search_space['batch_size']:
                combo_id = f'c{combo_index:03d}'
                sheet_name = f'{combo_id}_lr{self.format_lr(lr)}_bs{batch_size}'[:31]
                print(f'training {self.model_name}: model_id={model_id}, combo={combo_id}, batch={batch_size}, lr={lr}')

                train_loader, valid_loader = self.get_loader_from_subjects(
                    split['train_subjects'], split['valid_subjects'], self.model_name, batch_size, dev
                )

                all_y = train_loader.dataset.tensors[1]
                class_counts = all_y.sum(dim=0)
                total_samples = class_counts.sum()
                weights = total_samples / (len(class_counts) * class_counts)
                weights[1] *= self.asd_weight_multiplier
                weights = weights.to(dev, dtype=torch.float)

                model_class = getattr(sys.modules[__name__], self.model_name)
                model = model_class(self.n_channels, int(self.sfreq * self.window_sec), sfreq=self.sfreq)
                model.to(dev)

                if self.model_name == 'BalancedMultiScaleVGCN':
                    loss_fn = nn.NLLLoss(weight=weights)
                elif self.use_weighting:
                    loss_fn = nn.CrossEntropyLoss(weight=weights)
                else:
                    loss_fn = nn.CrossEntropyLoss()

                if self.model_name.startswith('AlanMultiBranch'):
                    params = alan_get_model_parms(model, lr=lr, branch_weight=0.6)
                    opt_fn = torch.optim.Adam(params, lr=lr)
                else:
                    opt_fn = torch.optim.Adam(model.parameters(), lr=lr)

                candidate_history = []
                best_valid_acc = -1.0
                best_valid_loss = None
                best_epoch = 0
                final_train_acc = 0
                final_valid_acc = 0

                for ep in range(self.epochs):
                    train_loss, train_acc = train_an_epoch(
                        model, train_loader, loss_fn, opt_fn, dev, self.model_name, self.args
                    )
                    valid_loss, valid_acc, _ = evaluate_an_epoch(
                        model, valid_loader, loss_fn, dev, self.model_name
                    )

                    if valid_acc > best_valid_acc:
                        best_valid_acc = valid_acc
                        best_valid_loss = valid_loss
                        best_epoch = ep + 1

                    final_train_acc = train_acc
                    final_valid_acc = valid_acc

                    candidate_history.append({
                        'epoch': ep + 1,
                        'train_loss': train_loss,
                        'train_acc': train_acc,
                        'valid_loss': valid_loss,
                        'valid_acc': valid_acc,
                    })

                top3 = self.get_top3_metrics(candidate_history)
                acc_curve, loss_curve = self.create_curve_plots(
                    model_id, combo_id, lr, batch_size, savepath, sheet_name, candidate_history
                )

                summary_rows.append({
                    'combo_id': combo_id,
                    'sheet_name': sheet_name,
                    'lr': lr,
                    'batch_size': batch_size,
                    'top3_valid_acc_mean': top3['top3_valid_acc_mean'],
                    'top3_valid_loss_mean': top3['top3_valid_loss_mean'],
                    'best_epoch': best_epoch,
                    'best_valid_acc': best_valid_acc,
                    'best_valid_loss': best_valid_loss,
                    'final_train_acc': final_train_acc,
                    'final_valid_acc': final_valid_acc,
                    'acc_curve': acc_curve,
                    'loss_curve': loss_curve,
                    'selected_in_this_model': 'no',
                })
                history_by_sheet[sheet_name] = candidate_history
                combo_index += 1

        summary_rows = sorted(
            summary_rows,
            key=lambda row: (-row['top3_valid_acc_mean'], row['top3_valid_loss_mean']),
        )
        for row in summary_rows:
            row['selected_in_this_model'] = 'no'
        summary_rows[0]['selected_in_this_model'] = 'yes'

        self.save_training_history(model_id, savepath, summary_rows, history_by_sheet)
        self.save_selected_params(model_id, savepath, summary_rows[0])
        return summary_rows

    def build_pilot_summary(self, model_summaries):
        combo_rows = {}
        for model_id, rows in model_summaries.items():
            for row in rows:
                combo_id = row['combo_id']
                if combo_id not in combo_rows:
                    combo_rows[combo_id] = {
                        'combo_id': combo_id,
                        'lr': row['lr'],
                        'batch_size': row['batch_size'],
                    }
                combo_rows[combo_id][f'{model_id}_top3_valid_acc'] = row['top3_valid_acc_mean']
                combo_rows[combo_id][f'{model_id}_top3_valid_loss'] = row['top3_valid_loss_mean']

        summary_rows = []
        for combo_id, row in combo_rows.items():
            acc_values = [row[f'{model_id}_top3_valid_acc'] for model_id in self.split_plan]
            loss_values = [row[f'{model_id}_top3_valid_loss'] for model_id in self.split_plan]
            mean_acc = sum(acc_values) / len(acc_values)
            std_acc = pd.Series(acc_values).std(ddof=0)
            mean_loss = sum(loss_values) / len(loss_values)
            row['mean_top3_valid_acc'] = mean_acc
            row['std_top3_valid_acc'] = std_acc
            row['mean_top3_valid_loss'] = mean_loss
            row['selected'] = 'no'
            summary_rows.append(row)

        summary_rows = sorted(
            summary_rows,
            key=lambda row: (-row['mean_top3_valid_acc'], row['std_top3_valid_acc'], row['mean_top3_valid_loss']),
        )
        for rank, row in enumerate(summary_rows, start=1):
            row['rank'] = rank
        summary_rows[0]['selected'] = 'yes'
        return summary_rows

    def save_pilot_summary(self, summary_rows):
        summary_path = self.pilot_root / f'{self.model_name}_pilot_summary.xlsx'
        columns = ['rank'] + [column for column in summary_rows[0] if column != 'rank']
        summary_df = pd.DataFrame(summary_rows)[columns]
        with pd.ExcelWriter(summary_path, engine='openpyxl') as writer:
            summary_df.to_excel(writer, sheet_name='summary', index=False)

    def save_train_config(self, selected_row):
        train_config = {
            'model_name': self.model_name,
            'config_source': 'pilot',
            'selected_from': f'pilot/{self.model_name}_pilot_summary.xlsx',
            'train_params': {
                'lr': selected_row['lr'],
                'batch_size': selected_row['batch_size'],
            },
        }
        with open(self.train_config_path, 'w', encoding='utf-8') as file:
            json.dump(train_config, file, indent=2, ensure_ascii=False)

    def train(self):
        print('Pilot Train ----------------------')
        set_seed(self.seed)
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.save_pilot_config()

        model_summaries = {}
        for model_id, split in self.split_plan.items():
            model_summaries[model_id] = self.train_one_model(model_id, split, dev)

        pilot_summary = self.build_pilot_summary(model_summaries)
        self.save_pilot_summary(pilot_summary)
        self.save_train_config(pilot_summary[0])
