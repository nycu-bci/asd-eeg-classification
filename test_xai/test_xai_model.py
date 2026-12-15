import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from captum.attr import NoiseTunnel, Saliency

from test.test_model import Test
from test_xai.interpretation import XAIInterpreter


DEFAULT_XAI_CONFIG = {
    'method': 'saliency',
    'sample_filter': 'correct_only',
    'attribution_target': 1,
    'primary_xai_variant': 'absolute_normalized',
    'freq_bands': ['all', 'delta', 'theta', 'alpha', 'beta', 'gamma'],
    'smoothgrad_samples': 16,
}


class TestXAI(Test):
    def __init__(self, *args, xai_config=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.test_root = self.model_root / 'test_xai'
        self.xai_config = dict(DEFAULT_XAI_CONFIG)
        if xai_config:
            self.xai_config.update(xai_config)
        self.validate_xai_config()

    def validate_xai_config(self):
        if self.xai_config['method'] not in {'saliency', 'smoothgrad', 'smoothgrad_sq', 'vargrad'}:
            raise ValueError(f"Unsupported XAI method: {self.xai_config['method']}")
        if self.xai_config['sample_filter'] not in {'all', 'correct_only', 'wrong_only'}:
            raise ValueError(f"Unsupported XAI sample_filter: {self.xai_config['sample_filter']}")
        target = self.xai_config['attribution_target']
        if target not in {0, 1, 'true', 'pred'}:
            raise ValueError(f'Unsupported attribution_target: {target}')

    def save_test_config(self, model_id, savepath, split, model_path):
        super().save_test_config(model_id, savepath, split, model_path)
        config = {
            'model_name': self.model_name,
            'model_id': model_id,
            'xai_config': self.xai_config,
            'xai_level': 'segment',
            'xai_base_values': 'signed_saliency_without_abs_or_normalization',
            'xai_normalization_scope': 'after_feature_extraction_per_subject',
            'xai_absolute_normalization': 'subject_percentile_normalize_clip_then_gamma_correction',
            'xai_absolute_percentile': 95,
            'xai_absolute_gamma': 0.5,
            'xai_signed_normalization': 'subject_abs_percentile_normalize_clip_then_signed_gamma_correction',
            'xai_signed_percentile': 95,
            'xai_signed_gamma': 0.5,
            'xai_topomap_source': 'welch_saliency_ssd_band_power',
            'xai_variants': [
                'signed_raw',
                'signed_normalized',
                'absolute_raw',
                'absolute_normalized',
            ],
            'channel_wise_normalization': False,
        }
        config_path = savepath / f'{self.get_output_prefix(model_id)}_xai_config.json'
        with open(config_path, 'w', encoding='utf-8') as file:
            json.dump(config, file, indent=2, ensure_ascii=False)

    def forward_model(self, model, x_batch):
        if self.model_name.startswith('AlanMultiBranch'):
            output, _ = model(x_batch)
            return output
        return model(x_batch)

    def attribution_targets(self, y_batch, predicted_labels):
        target = self.xai_config['attribution_target']
        if target == 'true':
            return y_batch.argmax(dim=1)
        if target == 'pred':
            return torch.LongTensor(predicted_labels).to(y_batch.device)
        return torch.full(
            (y_batch.shape[0],),
            int(target),
            device=y_batch.device,
            dtype=torch.long,
        )

    def compute_segment_saliency(self, model, test_loader, dev):
        method = self.xai_config['method']
        saliency = Saliency(lambda x: self.forward_model(model, x))
        noise_tunnel = NoiseTunnel(saliency) if method != 'saliency' else None

        segment_ids = []
        true_labels = []
        predicted_labels = []
        signed_saliency = []
        input_segments = []

        for x_batch, y_batch, segment_id_batch in test_loader:
            x_batch = x_batch.to(dev, dtype=torch.float)
            y_batch = y_batch.to(dev, dtype=torch.float)

            model.eval()
            with torch.no_grad():
                output = self.forward_model(model, x_batch)
                batch_predicted = output.argmax(dim=1).detach().cpu().tolist()

            x_for_attr = x_batch.detach().clone().requires_grad_(True)
            targets = self.attribution_targets(y_batch, batch_predicted)

            if method == 'saliency':
                attr = saliency.attribute(x_for_attr, target=targets, abs=False)
            else:
                attr = noise_tunnel.attribute(
                    x_for_attr,
                    target=targets,
                    abs=False,
                    nt_type=method,
                    nt_samples=int(self.xai_config.get('smoothgrad_samples', 16)),
                )

            attr_np = attr.detach().cpu().numpy()
            input_np = x_batch.detach().cpu().numpy()
            if attr_np.ndim > 3 and attr_np.shape[1] == 1:
                attr_np = np.squeeze(attr_np, axis=1)
            if input_np.ndim > 3 and input_np.shape[1] == 1:
                input_np = np.squeeze(input_np, axis=1)

            segment_ids.extend(segment_id_batch.detach().cpu().tolist())
            true_labels.extend(y_batch.argmax(dim=1).detach().cpu().tolist())
            predicted_labels.extend(batch_predicted)
            signed_saliency.append(attr_np)
            input_segments.append(input_np)

        return {
            'segment_ids': np.asarray(segment_ids),
            'true_labels': np.asarray(true_labels),
            'predicted_labels': np.asarray(predicted_labels),
            'signed_saliency': np.concatenate(signed_saliency, axis=0),
            'input_segments': np.concatenate(input_segments, axis=0),
        }

    def filter_xai_indices(self, saliency_result):
        sample_filter = self.xai_config['sample_filter']
        if sample_filter == 'all':
            return np.arange(len(saliency_result['segment_ids']))
        correct = saliency_result['true_labels'] == saliency_result['predicted_labels']
        if sample_filter == 'correct_only':
            return np.where(correct)[0]
        return np.where(~correct)[0]

    def build_xai_summary_rows(self, model_id, saliency_result, selected_indices):
        metadata_by_segment_id = self.get_metadata_by_segment_id()
        rows = []
        for saliency_index, source_index in enumerate(selected_indices):
            segment_id = int(saliency_result['segment_ids'][source_index])
            true_label = int(saliency_result['true_labels'][source_index])
            predicted_label = int(saliency_result['predicted_labels'][source_index])
            metadata = metadata_by_segment_id[segment_id]
            class_name = metadata['class_name']
            row = {
                'model_id': model_id,
                'segment_id': segment_id,
                'subject_id': metadata['subject_id'],
                'class_name': class_name,
                'true_label': true_label,
                'predicted_label': predicted_label,
                'correct': bool(true_label == predicted_label),
                'xai_group': f'{class_name}_correct' if true_label == predicted_label else f'{class_name}_wrong',
                'saliency_index': saliency_index,
                'source_saliency_index': int(source_index),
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

    def save_xai_outputs(self, model_id, savepath, saliency_result):
        selected_indices = self.filter_xai_indices(saliency_result)
        prefix = self.get_output_prefix(model_id)
        xai_name = self.build_xai_folder_name()
        xai_root = savepath / 'xai' / xai_name
        xai_root.mkdir(parents=True, exist_ok=True)

        selected_saliency = saliency_result['signed_saliency'][selected_indices]
        selected_inputs = saliency_result['input_segments'][selected_indices]
        selected_segment_ids = saliency_result['segment_ids'][selected_indices]
        selected_true_labels = saliency_result['true_labels'][selected_indices]
        selected_predicted_labels = saliency_result['predicted_labels'][selected_indices]

        np.savez_compressed(
            xai_root / 'segment_saliency_values.npz',
            signed_saliency=selected_saliency,
            input_segments=selected_inputs,
            segment_ids=selected_segment_ids,
            true_labels=selected_true_labels,
            predicted_labels=selected_predicted_labels,
        )

        summary_rows = self.build_xai_summary_rows(model_id, saliency_result, selected_indices)
        pd.DataFrame(summary_rows).to_excel(xai_root / 'segment_xai_summary.xlsx', index=False)

        result = {
            'summary_rows': summary_rows,
            'signed_saliency': selected_saliency,
            'input_segments': selected_inputs,
            'segment_ids': selected_segment_ids,
            'true_labels': selected_true_labels,
            'predicted_labels': selected_predicted_labels,
        }

        if len(selected_indices) == 0:
            print(f'No XAI samples selected for {prefix}; skip interpretation.')
            return result

        interpreter = XAIInterpreter(
            output_root=xai_root,
            selected_channels=self.selected_channels,
            sfreq=self.sfreq,
            freq_bands=self.xai_config['freq_bands'],
        )
        interpreter.export_all_variants(
            selected_saliency,
            selected_inputs,
            summary_rows,
            model_label=prefix,
        )
        return result

    def save_cross_fold_xai_outputs(self, xai_artifacts):
        artifacts = [
            artifact
            for artifact in xai_artifacts
            if len(artifact['summary_rows']) > 0
        ]
        if not artifacts:
            print('No XAI samples selected across folds; skip cross-fold subject comparison.')
            return

        xai_name = self.build_xai_folder_name()
        xai_root = self.test_root / 'xai' / xai_name
        xai_root.mkdir(parents=True, exist_ok=True)

        summary_rows = []
        saliency_chunks = []
        input_chunks = []
        segment_id_chunks = []
        true_label_chunks = []
        predicted_label_chunks = []

        for artifact in artifacts:
            start_index = len(summary_rows)
            for offset, row in enumerate(artifact['summary_rows']):
                row = dict(row)
                row['saliency_index'] = start_index + offset
                summary_rows.append(row)
            saliency_chunks.append(artifact['signed_saliency'])
            input_chunks.append(artifact['input_segments'])
            segment_id_chunks.append(artifact['segment_ids'])
            true_label_chunks.append(artifact['true_labels'])
            predicted_label_chunks.append(artifact['predicted_labels'])

        signed_saliency = np.concatenate(saliency_chunks, axis=0)
        input_segments = np.concatenate(input_chunks, axis=0)

        np.savez_compressed(
            xai_root / 'cross_fold_segment_saliency_values.npz',
            signed_saliency=signed_saliency,
            input_segments=input_segments,
            segment_ids=np.concatenate(segment_id_chunks),
            true_labels=np.concatenate(true_label_chunks),
            predicted_labels=np.concatenate(predicted_label_chunks),
        )
        pd.DataFrame(summary_rows).to_excel(
            xai_root / 'cross_fold_segment_xai_summary.xlsx',
            index=False,
        )

        interpreter = XAIInterpreter(
            output_root=xai_root,
            selected_channels=self.selected_channels,
            sfreq=self.sfreq,
            freq_bands=self.xai_config['freq_bands'],
        )
        interpreter.export_cross_fold_subject_comparison(
            signed_saliency,
            input_segments,
            summary_rows,
            model_label=self.model_name,
        )

    def build_xai_folder_name(self):
        target = self.xai_config['attribution_target']
        target_tag = f'target{target}'
        return f"{self.xai_config['sample_filter']}_{target_tag}_{self.xai_config['method']}"

    def test_one_model(self, model_id, split, dev):
        savepath = self.test_root / model_id
        savepath.mkdir(parents=True, exist_ok=True)
        batch_size = self.fixed_params['batch_size']
        test_samples = self.get_test_samples(split['test_subjects'])
        test_loader = self.create_test_loader(test_samples, dev, batch_size)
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
        )
        self.save_metrics(
            savepath / f'{self.get_output_prefix(model_id)}_test_metrics.xlsx',
            metrics_rows,
        )
        self.create_split_figures(model_id, savepath, segment_rows, trial_rows, subject_rows)
        self.create_tsne_figures(model_id, savepath, model, test_loader, segment_rows, trial_rows, dev)

        saliency_result = self.compute_segment_saliency(model, test_loader, dev)
        xai_artifact = self.save_xai_outputs(model_id, savepath, saliency_result)

        return segment_rows, trial_rows, subject_rows, metrics_rows, xai_artifact

    def create_test_loader(self, test_samples, dev, batch_size):
        from utils.segment_dataloader import create_segment_dataloader
        return create_segment_dataloader(
            test_samples,
            dev,
            batch_size,
            self.model_name,
            shuffle=False,
        )

    def test(self):
        print(f'\nTest XAI Stage for {self.model_name} ----------------------')
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.test_root.mkdir(parents=True, exist_ok=True)

        all_segment_rows = []
        all_trial_rows = []
        all_subject_rows = []
        split_metrics_rows = []
        all_xai_rows = []
        xai_artifacts = []

        for model_id, split in self.split_plan.items():
            print(f'\nTesting with XAI: {self.model_name} {model_id}')
            segment_rows, trial_rows, subject_rows, metrics_rows, xai_artifact = self.test_one_model(model_id, split, dev)
            all_segment_rows.extend(segment_rows)
            all_trial_rows.extend(trial_rows)
            all_subject_rows.extend(subject_rows)
            split_metrics_rows.extend(metrics_rows)
            all_xai_rows.extend(xai_artifact['summary_rows'])
            xai_artifacts.append(xai_artifact)

        self.save_predictions(
            self.test_root / f'{self.model_name}_test_predictions.xlsx',
            all_segment_rows,
            all_trial_rows,
            all_subject_rows,
        )

        overall_metrics_rows = [
            self.compute_metrics(all_segment_rows, 'segment', 'all'),
            self.compute_metrics(all_trial_rows, 'trial', 'all'),
            self.compute_metrics(all_subject_rows, 'subject', 'all'),
        ]
        with pd.ExcelWriter(self.test_root / f'{self.model_name}_test_metrics.xlsx', engine='openpyxl') as writer:
            pd.DataFrame(split_metrics_rows).to_excel(writer, sheet_name='Split_Metrics', index=False)
            pd.DataFrame(overall_metrics_rows).to_excel(writer, sheet_name='Overall_Metrics', index=False)

        with pd.ExcelWriter(self.test_root / f'{self.model_name}_xai_summary.xlsx', engine='openpyxl') as writer:
            pd.DataFrame(all_xai_rows).to_excel(writer, sheet_name='Segment_XAI_Summary', index=False)
            pd.DataFrame([self.xai_config]).to_excel(writer, sheet_name='XAI_Config', index=False)

        self.create_overall_figures(all_segment_rows, all_trial_rows, all_subject_rows)
        self.save_cross_fold_xai_outputs(xai_artifacts)
        print(f'\nTest XAI complete: {self.test_root}')
