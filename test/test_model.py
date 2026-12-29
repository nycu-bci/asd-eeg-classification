import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import torch

from models import *
from utils.dataset import load_training_dataset
from utils.segment_dataloader import create_segment_dataloader
from utils.segments import select_segment_samples


mne.set_log_level(verbose=0)


class Test:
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
        run_permutation_test=False,
        run_tsne=True,
        checkpoint_model_root=None,
    ):
        self.model_root = Path(model_root)
        self.checkpoint_model_root = (
            Path(checkpoint_model_root)
            if checkpoint_model_root is not None
            else self.model_root
        )
        self.model_name = model_name
        self.split_plan = split_plan
        self.fixed_params = dict(fixed_params)

        self.test_root = self.model_root / 'test'
        self.full_root = self.checkpoint_model_root / 'full'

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
        self.run_permutation_test = run_permutation_test
        self.run_tsne = run_tsne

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

        print(f'Test Loaded Segments: HC={len(self.hc_pool)}, ASD={len(self.asd_pool)}')

    def flatten_subjects(self, subjects):
        if isinstance(subjects, dict):
            flat = []
            for class_name in subjects:
                flat.extend(subjects[class_name])
            return flat
        return list(subjects)

    def get_test_samples(self, test_subjects):
        segment_samples = self.hc_pool + self.asd_pool
        task_names = sorted({row['task_name'] for row in self.segment_table})
        conditions = sorted({row['condition'] for row in self.segment_table})
        return select_segment_samples(
            segment_samples,
            self.segment_table,
            self.flatten_subjects(test_subjects),
            task_names,
            conditions,
        )

    def get_metadata_by_segment_id(self):
        return {
            row['segment_id']: row
            for row in self.segment_table
        }

    def build_model(self, tsne=False):
        model_class = getattr(sys.modules[__name__], self.model_name)
        return model_class(self.n_channels, int(self.sfreq * self.window_sec), sfreq=self.sfreq, tsne=tsne)

    def load_model(self, model_id, dev, tsne=False):
        model = self.build_model(tsne=tsne)
        model.to(dev)
        model_path = self.full_root / model_id / f'{self.get_output_prefix(model_id)}_best_model.pth'
        if not model_path.exists():
            raise ValueError(f'Full model weight not found: {model_path}')
        model.load_state_dict(torch.load(model_path, map_location=dev))
        model.eval()
        return model, model_path

    def predict_segments(self, model, test_loader, dev):
        segment_ids = []
        true_labels = []
        predicted_labels = []
        probabilities = []

        model.eval()
        with torch.no_grad():
            for x_batch, y_batch, segment_id_batch in test_loader:
                x_batch = x_batch.to(dev, dtype=torch.float)
                y_batch = y_batch.to(dev, dtype=torch.float)

                if self.model_name.startswith('AlanMultiBranch'):
                    output, _ = model(x_batch)
                else:
                    output = model(x_batch)

                probs = torch.softmax(output, dim=1)
                segment_ids.extend(segment_id_batch.detach().cpu().tolist())
                true_labels.extend(y_batch.argmax(dim=1).detach().cpu().tolist())
                predicted_labels.extend(output.argmax(dim=1).detach().cpu().tolist())
                probabilities.extend(probs.detach().cpu().numpy().tolist())

        return segment_ids, true_labels, predicted_labels, np.asarray(probabilities)

    def build_segment_predictions(self, model_id, segment_ids, true_labels, predicted_labels, probabilities):
        metadata_by_segment_id = self.get_metadata_by_segment_id()
        rows = []
        for idx, segment_id in enumerate(segment_ids):
            metadata = metadata_by_segment_id[segment_id]
            row = {
                'model_id': model_id,
                'segment_id': segment_id,
                'subject_id': metadata['subject_id'],
                'class_name': metadata['class_name'],
                'true_label': int(true_labels[idx]),
                'predicted_label': int(predicted_labels[idx]),
                'HCProbability': float(probabilities[idx, 0]),
                'ASDProbability': float(probabilities[idx, 1]),
                'correct': bool(true_labels[idx] == predicted_labels[idx]),
            }
            for key in [
                'task_name',
                'movement',
                'phase',
                'trial_index',
                'original_trial_index',
                'sourceTrialIndex',
                'exportEpochIndex',
                'condition',
                'segment_index',
                'start_sample',
                'end_sample',
                'start_time_sec',
                'end_time_sec',
                'source_file',
            ]:
                row[key] = metadata.get(key)
            rows.append(row)
        return rows

    def build_trial_predictions(self, segment_rows):
        frame = pd.DataFrame(segment_rows)
        group_keys = [
            'model_id',
            'subject_id',
            'class_name',
            'true_label',
            'task_name',
            'movement',
            'phase',
            'trial_index',
            'original_trial_index',
            'sourceTrialIndex',
            'exportEpochIndex',
            'condition',
        ]
        rows = []
        for group_values, group in frame.groupby(group_keys, dropna=False):
            group_dict = dict(zip(group_keys, group_values))
            hc_probability = float(group['HCProbability'].mean())
            asd_probability = float(group['ASDProbability'].mean())
            predicted_label = int(np.argmax([hc_probability, asd_probability]))
            true_label = int(group_dict['true_label'])
            rows.append({
                **group_dict,
                'predicted_label': predicted_label,
                'MeanHCProbability': hc_probability,
                'MeanASDProbability': asd_probability,
                'correct': bool(predicted_label == true_label),
                'segment_count': int(len(group)),
            })
        return rows

    def build_subject_predictions(self, segment_rows, trial_rows, *, equal_context=False):
        segment_frame = pd.DataFrame(segment_rows)
        trial_frame = pd.DataFrame(trial_rows)
        group_keys = ['model_id', 'subject_id', 'class_name', 'true_label']
        probability_columns = ['MeanHCProbability', 'MeanASDProbability']
        rows = []
        for group_values, group in trial_frame.groupby(group_keys, dropna=False):
            group_dict = dict(zip(group_keys, group_values))
            probabilities = group[probability_columns]
            if equal_context and 'task_name' in group and group['task_name'].nunique(dropna=False) > 1:
                probabilities = group.groupby('task_name', dropna=False)[probability_columns].mean()
            hc_probability = float(probabilities['MeanHCProbability'].mean())
            asd_probability = float(probabilities['MeanASDProbability'].mean())
            predicted_label = int(np.argmax([hc_probability, asd_probability]))
            true_label = int(group_dict['true_label'])
            subject_segment_rows = segment_frame[
                (segment_frame['model_id'] == group_dict['model_id'])
                & (segment_frame['subject_id'] == group_dict['subject_id'])
            ]
            rows.append({
                **group_dict,
                'predicted_label': predicted_label,
                'MeanHCProbability': hc_probability,
                'MeanASDProbability': asd_probability,
                'correct': bool(predicted_label == true_label),
                'trial_count': int(len(group)),
                'segment_count': int(len(subject_segment_rows)),
                'segment_accuracy': float(subject_segment_rows['correct'].mean()),
                'trial_accuracy': float(group['correct'].mean()),
            })
        return rows

    def compute_metrics(self, rows, level, model_id):
        frame = pd.DataFrame(rows)
        if frame.empty:
            return {
                'model_id': model_id,
                'level': level,
                'accuracy': 0,
                'balanced_accuracy': 0,
                'sensitivity': 0,
                'specificity': 0,
                'macro_precision': 0,
                'macro_f1': 0,
                'asd_precision': 0,
                'asd_recall': 0,
                'asd_f1': 0,
                'asd_f2': 0,
                'control_precision': 0,
                'control_recall': 0,
                'control_f1': 0,
                'n_asd': 0,
                'n_control': 0,
                'tp': 0,
                'fp': 0,
                'tn': 0,
                'fn': 0,
                'n_samples': 0,
            }

        y_true = frame['true_label'].astype(int).to_numpy()
        y_pred = frame['predicted_label'].astype(int).to_numpy()
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())

        def safe_div(numerator, denominator):
            return float(numerator / denominator) if denominator else 0.0

        n_asd = tp + fn
        n_control = tn + fp
        n_samples = n_asd + n_control

        asd_precision = safe_div(tp, tp + fp)
        asd_recall = safe_div(tp, tp + fn)
        asd_f1 = safe_div(2 * asd_precision * asd_recall, asd_precision + asd_recall)
        asd_f2 = safe_div(
            5 * asd_precision * asd_recall,
            4 * asd_precision + asd_recall,
        )
        control_precision = safe_div(tn, tn + fn)
        control_recall = safe_div(tn, tn + fp)
        control_f1 = safe_div(
            2 * control_precision * control_recall,
            control_precision + control_recall,
        )

        sensitivity = asd_recall
        specificity = control_recall
        return {
            'model_id': model_id,
            'level': level,
            'accuracy': safe_div(tp + tn, n_samples),
            'balanced_accuracy': (sensitivity + specificity) / 2,
            'sensitivity': sensitivity,
            'specificity': specificity,
            'macro_precision': (asd_precision + control_precision) / 2,
            'macro_f1': (asd_f1 + control_f1) / 2,
            'asd_precision': asd_precision,
            'asd_recall': asd_recall,
            'asd_f1': asd_f1,
            'asd_f2': asd_f2,
            'control_precision': control_precision,
            'control_recall': control_recall,
            'control_f1': control_f1,
            'n_asd': n_asd,
            'n_control': n_control,
            'tp': tp,
            'fp': fp,
            'tn': tn,
            'fn': fn,
            'n_samples': n_samples,
        }

    def save_predictions(self, path, segment_rows, trial_rows, subject_rows, *, equal_context_rows=None):
        with pd.ExcelWriter(path, engine='openpyxl') as writer:
            pd.DataFrame(segment_rows).to_excel(writer, sheet_name='Segment_Predictions', index=False)
            pd.DataFrame(trial_rows).to_excel(writer, sheet_name='Trial_Predictions', index=False)
            pd.DataFrame(subject_rows).to_excel(writer, sheet_name='Subject_Predictions', index=False)
            if equal_context_rows is not None:
                pd.DataFrame(equal_context_rows).to_excel(writer, sheet_name='Subject_Equal_Context', index=False)

    def save_metrics(self, path, metrics_rows, sheet_name='Metrics', *, equal_context_metrics=None):
        with pd.ExcelWriter(path, engine='openpyxl') as writer:
            pd.DataFrame(metrics_rows).to_excel(writer, sheet_name=sheet_name, index=False)
            if equal_context_metrics is not None:
                pd.DataFrame(equal_context_metrics).to_excel(writer, sheet_name='Equal_Context_Metrics', index=False)

    def save_test_config(self, model_id, savepath, split, model_path):
        try:
            stored_model_path = str(model_path.relative_to(self.model_root))
        except ValueError:
            # Cross-task evaluation may load a checkpoint from a different run
            # root, so an absolute path is required in that case.
            stored_model_path = str(model_path.resolve())

        config = {
            'model_name': self.model_name,
            'model_id': model_id,
            'model_path': stored_model_path,
            'checkpoint_model_root': str(self.checkpoint_model_root.resolve()),
            'test_subjects': split['test_subjects'],
            'fixed_params': self.fixed_params,
            'n_channels': self.n_channels,
            'n_times': int(self.sfreq * self.window_sec),
            'sfreq': self.sfreq,
            'run_permutation_test': self.run_permutation_test,
            'run_tsne': self.run_tsne,
        }
        config_path = savepath / f'{self.get_output_prefix(model_id)}_test_config.json'
        with open(config_path, 'w', encoding='utf-8') as file:
            json.dump(config, file, indent=2, ensure_ascii=False)

    def plot_confusion_matrix(self, rows, path, title):
        metrics = self.compute_metrics(rows, level='plot', model_id='plot')
        matrix = np.array([
            [metrics['tn'], metrics['fp']],
            [metrics['fn'], metrics['tp']],
        ])

        plt.figure(figsize=(5, 4))
        plt.imshow(matrix, cmap='Blues')
        plt.title(title)
        plt.xticks([0, 1], ['Control', 'ASD'])
        plt.yticks([0, 1], ['Control', 'ASD'])
        plt.xlabel('Predicted')
        plt.ylabel('True')
        for row_idx in range(2):
            for col_idx in range(2):
                plt.text(col_idx, row_idx, str(matrix[row_idx, col_idx]), ha='center', va='center')
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()

    def collect_features(self, model, test_loader, dev):
        features = []
        segment_ids = []
        model.eval()
        with torch.no_grad():
            for x_batch, _y_batch, segment_id_batch in test_loader:
                x_batch = x_batch.to(dev, dtype=torch.float)
                if self.model_name.startswith('AlanMultiBranch'):
                    output, _ = model(x_batch)
                else:
                    output = model(x_batch)
                output = output.detach().cpu().numpy()
                if output.ndim > 2:
                    output = output.reshape(output.shape[0], -1)
                features.append(output)
                segment_ids.extend(segment_id_batch.detach().cpu().tolist())
        return np.concatenate(features), segment_ids

    def plot_tsne(self, features, labels, path, title):
        if len(features) < 3:
            return
        try:
            from sklearn.manifold import TSNE
        except ImportError:
            print('sklearn is not installed; skip t-SNE plot.')
            return

        perplexity = min(30, max(2, len(features) // 3))
        if perplexity >= len(features):
            perplexity = len(features) - 1
        embedded = TSNE(
            n_components=2,
            random_state=self.seed,
            perplexity=perplexity,
            init='pca',
            learning_rate='auto',
        ).fit_transform(features)

        unique_labels = list(dict.fromkeys(labels))
        color_map = {
            label: plt.cm.tab20(idx % 20)
            for idx, label in enumerate(unique_labels)
        }
        plt.figure(figsize=(7, 6))
        for label in unique_labels:
            indices = [idx for idx, item in enumerate(labels) if item == label]
            plt.scatter(
                embedded[indices, 0],
                embedded[indices, 1],
                s=12,
                alpha=0.75,
                label=str(label),
                color=color_map[label],
            )
        plt.title(title)
        plt.legend(fontsize=8, markerscale=1.5)
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()

    def create_split_figures(self, model_id, savepath, segment_rows, trial_rows, subject_rows):
        figures_dir = savepath / 'figures'
        figures_dir.mkdir(parents=True, exist_ok=True)
        prefix = self.get_output_prefix(model_id)
        self.plot_confusion_matrix(
            segment_rows,
            figures_dir / f'{prefix}_segment_confusion_matrix.png',
            f'{self.model_name} {model_id} Segment Confusion Matrix',
        )
        self.plot_confusion_matrix(
            trial_rows,
            figures_dir / f'{prefix}_trial_confusion_matrix.png',
            f'{self.model_name} {model_id} Trial Confusion Matrix',
        )
        self.plot_confusion_matrix(
            subject_rows,
            figures_dir / f'{prefix}_subject_confusion_matrix.png',
            f'{self.model_name} {model_id} Subject Confusion Matrix',
        )

    def create_overall_figures(self, segment_rows, trial_rows, subject_rows):
        figures_dir = self.test_root / 'figures'
        figures_dir.mkdir(parents=True, exist_ok=True)
        self.plot_confusion_matrix(
            segment_rows,
            figures_dir / f'{self.model_name}_segment_confusion_matrix.png',
            f'{self.model_name} Segment Confusion Matrix',
        )
        self.plot_confusion_matrix(
            trial_rows,
            figures_dir / f'{self.model_name}_trial_confusion_matrix.png',
            f'{self.model_name} Trial Confusion Matrix',
        )
        self.plot_confusion_matrix(
            subject_rows,
            figures_dir / f'{self.model_name}_subject_confusion_matrix.png',
            f'{self.model_name} Subject Confusion Matrix',
        )

    def create_tsne_figures(self, model_id, savepath, model, test_loader, segment_rows, trial_rows, dev):
        if not self.run_tsne:
            return

        features, feature_segment_ids = self.collect_features(model, test_loader, dev)
        feature_frame = pd.DataFrame({
            'segment_id': feature_segment_ids,
            'feature_index': range(len(feature_segment_ids)),
        })
        segment_frame = pd.DataFrame(segment_rows)
        merged = feature_frame.merge(
            segment_frame[['segment_id', 'class_name', 'subject_id', 'trial_index']],
            on='segment_id',
            how='left',
        )
        figures_dir = savepath / 'figures'
        figures_dir.mkdir(parents=True, exist_ok=True)
        prefix = self.get_output_prefix(model_id)

        class_labels = merged['class_name'].tolist()
        subject_labels = merged['subject_id'].tolist()
        self.plot_tsne(
            features,
            class_labels,
            figures_dir / f'{prefix}_segment_tsne_by_class.png',
            f'{self.model_name} {model_id} Segment t-SNE by Class',
        )
        self.plot_tsne(
            features,
            subject_labels,
            figures_dir / f'{prefix}_segment_tsne_by_subject.png',
            f'{self.model_name} {model_id} Segment t-SNE by Subject',
        )

        trial_features = []
        trial_class_labels = []
        trial_subject_labels = []
        for _, trial_row in pd.DataFrame(trial_rows).iterrows():
            mask = (
                (segment_frame['subject_id'] == trial_row['subject_id'])
                & (segment_frame['trial_index'] == trial_row['trial_index'])
            )
            trial_segment_ids = set(segment_frame.loc[mask, 'segment_id'].tolist())
            feature_indices = [
                idx
                for idx, segment_id in enumerate(feature_segment_ids)
                if segment_id in trial_segment_ids
            ]
            if not feature_indices:
                continue
            trial_features.append(features[feature_indices].mean(axis=0))
            trial_class_labels.append(trial_row['class_name'])
            trial_subject_labels.append(trial_row['subject_id'])

        if trial_features:
            trial_features = np.asarray(trial_features)
            self.plot_tsne(
                trial_features,
                trial_class_labels,
                figures_dir / f'{prefix}_trial_tsne_by_class.png',
                f'{self.model_name} {model_id} Trial t-SNE by Class',
            )
            self.plot_tsne(
                trial_features,
                trial_subject_labels,
                figures_dir / f'{prefix}_trial_tsne_by_subject.png',
                f'{self.model_name} {model_id} Trial t-SNE by Subject',
            )

    def test_one_model(self, model_id, split, dev):
        savepath = self.test_root / model_id
        savepath.mkdir(parents=True, exist_ok=True)
        batch_size = self.fixed_params['batch_size']
        test_samples = self.get_test_samples(split['test_subjects'])
        test_loader = create_segment_dataloader(
            test_samples,
            dev,
            batch_size,
            self.model_name,
            shuffle=False,
        )
        model, model_path = self.load_model(model_id, dev)
        self.save_test_config(model_id, savepath, split, model_path)

        segment_ids, true_labels, predicted_labels, probabilities = self.predict_segments(model, test_loader, dev)
        segment_rows = self.build_segment_predictions(
            model_id,
            segment_ids,
            true_labels,
            predicted_labels,
            probabilities,
        )
        trial_rows = self.build_trial_predictions(segment_rows)
        subject_rows = self.build_subject_predictions(segment_rows, trial_rows)
        equal_context_rows = self.build_subject_predictions(segment_rows, trial_rows, equal_context=True)
        metrics_rows = [
            self.compute_metrics(segment_rows, 'segment', model_id),
            self.compute_metrics(trial_rows, 'trial', model_id),
            self.compute_metrics(subject_rows, 'subject', model_id),
        ]

        self.save_predictions(
            savepath / f'{self.get_output_prefix(model_id)}_test_predictions.xlsx',
            segment_rows,
            trial_rows,
            subject_rows,
            equal_context_rows=equal_context_rows,
        )
        self.save_metrics(
            savepath / f'{self.get_output_prefix(model_id)}_test_metrics.xlsx',
            metrics_rows,
            equal_context_metrics=[self.compute_metrics(equal_context_rows, 'subject', model_id)],
        )
        self.create_split_figures(model_id, savepath, segment_rows, trial_rows, subject_rows)
        self.create_tsne_figures(model_id, savepath, model, test_loader, segment_rows, trial_rows, dev)

        return segment_rows, trial_rows, subject_rows, metrics_rows

    def test(self):
        print(f'\nTest Stage for {self.model_name} ----------------------')
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.test_root.mkdir(parents=True, exist_ok=True)

        all_segment_rows = []
        all_trial_rows = []
        all_subject_rows = []
        split_metrics_rows = []

        for model_id, split in self.split_plan.items():
            print(f'\nTesting: {self.model_name} {model_id}')
            segment_rows, trial_rows, subject_rows, metrics_rows = self.test_one_model(model_id, split, dev)
            all_segment_rows.extend(segment_rows)
            all_trial_rows.extend(trial_rows)
            all_subject_rows.extend(subject_rows)
            split_metrics_rows.extend(metrics_rows)

        all_equal_context_rows = self.build_subject_predictions(
            all_segment_rows, all_trial_rows, equal_context=True,
        )
        self.save_predictions(
            self.test_root / f'{self.model_name}_test_predictions.xlsx',
            all_segment_rows,
            all_trial_rows,
            all_subject_rows,
            equal_context_rows=all_equal_context_rows,
        )

        overall_metrics_rows = [
            self.compute_metrics(all_segment_rows, 'segment', 'all'),
            self.compute_metrics(all_trial_rows, 'trial', 'all'),
            self.compute_metrics(all_subject_rows, 'subject', 'all'),
        ]
        with pd.ExcelWriter(self.test_root / f'{self.model_name}_test_metrics.xlsx', engine='openpyxl') as writer:
            pd.DataFrame(split_metrics_rows).to_excel(writer, sheet_name='Split_Metrics', index=False)
            pd.DataFrame(overall_metrics_rows).to_excel(writer, sheet_name='Overall_Metrics', index=False)
            equal_context_split_metrics = [
                self.compute_metrics(
                    [row for row in all_equal_context_rows if row['model_id'] == model_id],
                    'subject',
                    model_id,
                )
                for model_id in self.split_plan
            ]
            pd.DataFrame(equal_context_split_metrics).to_excel(writer, sheet_name='Equal_Context_Split_Metrics', index=False)
            equal_context_overall = self.compute_metrics(all_equal_context_rows, 'subject', 'all')
            pd.DataFrame([equal_context_overall]).to_excel(writer, sheet_name='Equal_Context_Overall_Metrics', index=False)

        self.create_overall_figures(all_segment_rows, all_trial_rows, all_subject_rows)
        print(f'\nTest complete: {self.test_root}')
