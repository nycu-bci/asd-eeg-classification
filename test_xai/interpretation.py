from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import scipy.signal


FREQUENCY_BANDS = {
    'all': (1, 40),
    'delta': (1, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 40),
}

ABSOLUTE_NORMALIZED_GAMMA = 0.5
ABSOLUTE_NORMALIZED_PERCENTILE = 95
SIGNED_NORMALIZED_GAMMA = 0.5
SIGNED_NORMALIZED_PERCENTILE = 95


class XAIInterpreter:
    def __init__(self, output_root, selected_channels, sfreq, freq_bands=None):
        self.output_root = Path(output_root)
        self.selected_channels = list(selected_channels)
        self.sfreq = float(sfreq)
        self.freq_bands = list(freq_bands or FREQUENCY_BANDS)
        unknown_bands = sorted(set(self.freq_bands) - set(FREQUENCY_BANDS))
        if unknown_bands:
            raise ValueError(f'Unknown frequency bands: {unknown_bands}')

    def export_all_variants(self, signed_saliency, input_segments, summary_rows, model_label):
        variants = {
            'signed_raw': signed_saliency,
            'signed_normalized': signed_saliency,
            'absolute_raw': np.abs(signed_saliency),
            'absolute_normalized': np.abs(signed_saliency),
        }
        for variant_name, values in variants.items():
            self.export_variant(
                variant_name,
                values,
                signed_saliency,
                input_segments,
                summary_rows,
                model_label,
            )

    def export_cross_fold_subject_comparison(self, signed_saliency, input_segments, summary_rows, model_label):
        variants = {
            'signed_raw': signed_saliency,
            'signed_normalized': signed_saliency,
            'absolute_raw': np.abs(signed_saliency),
            'absolute_normalized': np.abs(signed_saliency),
        }
        metadata = pd.DataFrame(summary_rows)
        figure_root = self.output_root / 'figures'

        for variant_name, saliency in variants.items():
            frequency_bin_df, _, channel_frequency_df = self.build_frequency_values(
                saliency,
                signed_saliency,
                input_segments,
                metadata,
                variant_name,
            )
            frequency_bin_df = self.normalize_dataframe_values(
                frequency_bin_df,
                'mean_saliency_ssd',
                ['model_id', 'class_name', 'subject_id'],
                variant_name,
            )
            channel_frequency_df = self.normalize_dataframe_values(
                channel_frequency_df,
                'mean_band_saliency',
                ['model_id', 'class_name', 'subject_id'],
                variant_name,
            )
            self.plot_subject_comparison_reports(
                frequency_bin_df,
                channel_frequency_df,
                figure_root / variant_name / 'cross_fold_subject_comparison',
                model_label,
                variant_name,
            )

    @staticmethod
    def normalize_signed_values(values):
        signs = np.sign(values)
        magnitudes = np.abs(values)
        scale = np.nanpercentile(magnitudes, SIGNED_NORMALIZED_PERCENTILE)
        if not np.isfinite(scale) or scale <= 0:
            scale = np.nanmax(magnitudes)
        normalized_magnitude = magnitudes / (scale + 1e-12)
        normalized_magnitude = np.clip(normalized_magnitude, 0.0, 1.0)
        gamma_magnitude = np.power(normalized_magnitude, SIGNED_NORMALIZED_GAMMA)
        return signs * gamma_magnitude

    @staticmethod
    def normalize_absolute_values(values):
        scale = np.nanpercentile(values, ABSOLUTE_NORMALIZED_PERCENTILE)
        if not np.isfinite(scale) or scale <= 0:
            scale = np.nanmax(values)
        normalized = values / (scale + 1e-12)
        normalized = np.clip(normalized, 0.0, 1.0)
        return np.power(normalized, ABSOLUTE_NORMALIZED_GAMMA)

    def normalize_dataframe_values(self, dataframe, value_column, group_keys, variant_name):
        if dataframe.empty or not variant_name.endswith('normalized'):
            return dataframe
        dataframe = dataframe.copy()

        def normalize_group(group):
            values = group[value_column].to_numpy(dtype=float)
            if variant_name.startswith('signed'):
                group[value_column] = self.normalize_signed_values(values)
            else:
                group[value_column] = self.normalize_absolute_values(values)
            return group

        return (
            dataframe
            .groupby(group_keys, dropna=False, group_keys=False)
            .apply(normalize_group)
            .reset_index(drop=True)
        )

    def export_variant(self, variant_name, saliency, signed_saliency, input_segments, summary_rows, model_label):
        variant_root = self.output_root / 'values' / variant_name
        figure_root = self.output_root / 'figures' / variant_name
        variant_root.mkdir(parents=True, exist_ok=True)
        (figure_root / 'ssd').mkdir(parents=True, exist_ok=True)
        (figure_root / 'band_topo').mkdir(parents=True, exist_ok=True)

        metadata = pd.DataFrame(summary_rows)
        channel_df = self.build_channel_values(saliency, metadata)
        frequency_bin_df, frequency_band_df, channel_frequency_df = self.build_frequency_values(
            saliency,
            signed_saliency,
            input_segments,
            metadata,
            variant_name,
        )
        channel_df = self.normalize_dataframe_values(
            channel_df,
            'mean_saliency',
            ['model_id', 'class_name', 'subject_id'],
            variant_name,
        )
        frequency_bin_df = self.normalize_dataframe_values(
            frequency_bin_df,
            'mean_saliency_ssd',
            ['model_id', 'class_name', 'subject_id'],
            variant_name,
        )
        frequency_band_df = self.normalize_dataframe_values(
            frequency_band_df,
            'mean_band_saliency',
            ['model_id', 'class_name', 'subject_id'],
            variant_name,
        )
        channel_frequency_df = self.normalize_dataframe_values(
            channel_frequency_df,
            'mean_band_saliency',
            ['model_id', 'class_name', 'subject_id'],
            variant_name,
        )

        self.write_segment_and_average(
            channel_df,
            variant_root / 'segment_channel_values.xlsx',
            variant_root / 'average_channel_values.xlsx',
            ['class_name', 'channel'],
            'mean_saliency',
        )
        self.write_segment_and_average(
            frequency_bin_df,
            variant_root / 'segment_frequency_bin_values.xlsx',
            variant_root / 'average_frequency_bin_values.xlsx',
            ['class_name', 'frequency_hz'],
            'mean_saliency_ssd',
        )
        self.write_segment_and_average(
            frequency_band_df,
            variant_root / 'segment_frequency_band_values.xlsx',
            variant_root / 'average_frequency_band_values.xlsx',
            ['class_name', 'band'],
            'mean_band_saliency',
        )
        self.write_segment_and_average(
            channel_frequency_df,
            variant_root / 'segment_channel_frequency_values.xlsx',
            variant_root / 'average_channel_frequency_values.xlsx',
            ['class_name', 'channel', 'band'],
            'mean_band_saliency',
        )

        self.plot_ssd(
            frequency_bin_df,
            figure_root / 'ssd' / f'{model_label}_{variant_name}_ssd.png',
            f'{model_label} {variant_name} saliency SSD',
        )
        self.plot_band_topomaps(
            channel_frequency_df,
            figure_root / 'band_topo',
            model_label,
            variant_name,
        )
        self.plot_subject_summaries(
            frequency_bin_df,
            channel_frequency_df,
            figure_root / 'subject',
            model_label,
            variant_name,
        )
        self.plot_combined_group_report(
            frequency_bin_df,
            channel_frequency_df,
            figure_root / 'combined',
            model_label,
            variant_name,
        )
        self.plot_subject_comparison_reports(
            frequency_bin_df,
            channel_frequency_df,
            figure_root / 'subject_comparison',
            model_label,
            variant_name,
        )

    def metadata_columns(self, metadata):
        keep = [
            'model_id',
            'segment_id',
            'subject_id',
            'class_name',
            'true_label',
            'predicted_label',
            'correct',
            'task_name',
            'phase',
            'condition',
            'trial_index',
            'original_trial_index',
            'sourceTrialIndex',
            'exportEpochIndex',
            'segment_index',
            'xai_group',
            'saliency_index',
        ]
        return [column for column in keep if column in metadata.columns]

    def build_channel_values(self, saliency, metadata):
        rows = []
        metadata_cols = self.metadata_columns(metadata)
        channel_values = saliency.mean(axis=2)
        for saliency_index, meta_row in metadata.iterrows():
            base = meta_row[metadata_cols].to_dict()
            for channel_index, channel in enumerate(self.selected_channels):
                rows.append({
                    **base,
                    'channel': channel,
                    'mean_saliency': float(channel_values[saliency_index, channel_index]),
                })
        return pd.DataFrame(rows)

    def build_frequency_values(self, saliency, signed_saliency, input_segments, metadata, variant_name):
        frequency_rows = []
        channel_frequency_rows = []
        metadata_cols = self.metadata_columns(metadata)
        nperseg = min(int(self.sfreq), saliency.shape[-1])
        noverlap = min(nperseg // 2, nperseg - 1)

        for saliency_index, segment_saliency in enumerate(saliency):
            freqs, psd = scipy.signal.welch(
                segment_saliency,
                fs=self.sfreq,
                nperseg=nperseg,
                noverlap=noverlap,
                axis=-1,
            )
            frequency_mask = (freqs >= 0.5) & (freqs <= min(40.0, self.sfreq / 2.0))
            freqs = freqs[frequency_mask]
            psd = psd[:, frequency_mask]
            mean_psd = psd.mean(axis=0)
            base = metadata.iloc[saliency_index][metadata_cols].to_dict()

            for frequency_hz, value in zip(freqs, mean_psd):
                frequency_rows.append({
                    **base,
                    'frequency_hz': float(frequency_hz),
                    'mean_saliency_ssd': float(value),
                })

            for band in self.freq_bands:
                low, high = FREQUENCY_BANDS[band]
                band_mask = (freqs >= low) & (freqs < high)
                if not np.any(band_mask):
                    continue
                band_by_channel = psd[:, band_mask].mean(axis=1)
                for channel, value in zip(self.selected_channels, band_by_channel):
                    channel_frequency_rows.append({
                        **base,
                        'channel': channel,
                        'band': band,
                        'mean_band_saliency': float(value),
                    })

        channel_frequency_df = pd.DataFrame(channel_frequency_rows)
        if channel_frequency_df.empty:
            frequency_band_df = pd.DataFrame()
        else:
            band_group_keys = self.metadata_columns(metadata) + ['band']
            frequency_band_df = (
                channel_frequency_df
                .groupby(band_group_keys, dropna=False, as_index=False)['mean_band_saliency']
                .mean()
            )

        return (
            pd.DataFrame(frequency_rows),
            frequency_band_df,
            channel_frequency_df,
        )

    def write_segment_and_average(self, segment_df, segment_path, average_path, group_keys, value_column):
        segment_df.to_excel(segment_path, index=False)
        if segment_df.empty:
            pd.DataFrame().to_excel(average_path, index=False)
            return
        average_df = (
            segment_df
            .groupby(group_keys, as_index=False)
            .agg(
                mean_value=(value_column, 'mean'),
                std_value=(value_column, 'std'),
                n_segments=('segment_id', 'nunique'),
            )
        )
        average_df.to_excel(average_path, index=False)

    def plot_ssd(self, frequency_bin_df, path, title):
        if frequency_bin_df.empty:
            return
        plt.figure(figsize=(12, 5))
        for class_name, group in frequency_bin_df.groupby('class_name'):
            curve = (
                group
                .groupby('frequency_hz', as_index=False)['mean_saliency_ssd']
                .mean()
                .sort_values('frequency_hz')
            )
            plt.plot(
                curve['frequency_hz'],
                curve['mean_saliency_ssd'],
                linewidth=2.5,
                label=str(class_name),
            )
        for x_tick in [4, 8, 13, 30]:
            plt.axvline(x=x_tick, color='0.55', linestyle='--', linewidth=1)
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('Mean saliency SSD')
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(path, dpi=180)
        plt.close()

    def plot_band_topomaps(self, channel_frequency_df, output_dir, model_label, variant_name):
        if channel_frequency_df.empty:
            return
        montage = mne.channels.make_standard_montage('standard_1020')
        positions = montage.get_positions()['ch_pos']
        missing_channels = [channel for channel in self.selected_channels if channel not in positions]
        if missing_channels:
            print(f'Skip topomap; channels not found in standard_1020: {missing_channels}')
            return
        pos = np.array([positions[channel][:2] for channel in self.selected_channels])

        for band in self.freq_bands:
            band_df = channel_frequency_df[channel_frequency_df['band'] == band]
            if band_df.empty:
                continue
            class_values = {}
            for class_name, group in band_df.groupby('class_name'):
                values_by_channel = (
                    group
                    .groupby('channel')['mean_band_saliency']
                    .mean()
                    .reindex(self.selected_channels)
                )
                if values_by_channel.isna().any():
                    continue
                class_values[class_name] = values_by_channel.to_numpy()
            if not class_values:
                continue

            cmap, vmin, vmax = self.topomap_style(list(class_values.values()), variant_name)
            fig, axes = plt.subplots(1, len(class_values), figsize=(6 * len(class_values) + 1.2, 5))
            if len(class_values) == 1:
                axes = [axes]
            images = []
            for ax, (class_name, values) in zip(axes, class_values.items()):
                image, _ = mne.viz.plot_topomap(
                    values,
                    pos=pos,
                    axes=ax,
                    show=False,
                    contours=0,
                    cmap=cmap,
                    vlim=(vmin, vmax),
                )
                images.append(image)
                ax.set_title(f'{class_name} {band}')
                for channel, channel_pos in zip(self.selected_channels, pos):
                    ax.text(channel_pos[0], channel_pos[1], channel, ha='center', va='center', fontsize=8)
            fig.suptitle(f'{model_label} {variant_name} {band} topomap')
            fig.subplots_adjust(left=0.04, right=0.88, top=0.84, bottom=0.08, wspace=0.24)
            cbar_ax = fig.add_axes([0.91, 0.18, 0.018, 0.58])
            fig.colorbar(images[0], cax=cbar_ax, orientation='vertical')
            fig.savefig(output_dir / f'{model_label}_{variant_name}_{band}_topomap.png', dpi=180)
            plt.close(fig)

    def plot_subject_summaries(self, frequency_bin_df, channel_frequency_df, output_dir, model_label, variant_name):
        if frequency_bin_df.empty or channel_frequency_df.empty:
            return
        output_dir.mkdir(parents=True, exist_ok=True)
        montage = mne.channels.make_standard_montage('standard_1020')
        positions = montage.get_positions()['ch_pos']
        missing_channels = [channel for channel in self.selected_channels if channel not in positions]
        if missing_channels:
            print(f'Skip subject topomaps; channels not found in standard_1020: {missing_channels}')
            return
        pos = np.array([positions[channel][:2] for channel in self.selected_channels])

        subject_keys = (
            channel_frequency_df[['class_name', 'subject_id']]
            .drop_duplicates()
            .sort_values(['class_name', 'subject_id'])
            .itertuples(index=False, name=None)
        )

        global_topomap_values = [channel_frequency_df['mean_band_saliency'].to_numpy()]
        cmap, shared_min, shared_max = self.topomap_style(global_topomap_values, variant_name)
        global_ssd_max = frequency_bin_df['mean_saliency_ssd'].max()
        if not np.isfinite(global_ssd_max) or global_ssd_max <= 0:
            global_ssd_max = 1.0

        for class_name, subject_id in subject_keys:
            subject_frequency = frequency_bin_df[
                (frequency_bin_df['class_name'] == class_name)
                & (frequency_bin_df['subject_id'] == subject_id)
            ]
            subject_channel_frequency = channel_frequency_df[
                (channel_frequency_df['class_name'] == class_name)
                & (channel_frequency_df['subject_id'] == subject_id)
            ]
            if subject_frequency.empty or subject_channel_frequency.empty:
                continue

            band_values = {}
            for band in self.freq_bands:
                band_df = subject_channel_frequency[subject_channel_frequency['band'] == band]
                if band_df.empty:
                    continue
                values = (
                    band_df
                    .groupby('channel')['mean_band_saliency']
                    .mean()
                    .reindex(self.selected_channels)
                )
                if values.isna().any():
                    continue
                band_values[band] = values.to_numpy()
            if not band_values:
                continue

            n_bands = len(band_values)
            fig = plt.figure(figsize=(3.4 * n_bands + 1.4, 8.2), facecolor='white')
            grid_rows = 5
            grid_cols = n_bands
            images = []
            for col_idx, (band, values) in enumerate(band_values.items()):
                ax = plt.subplot2grid((grid_rows, grid_cols), (0, col_idx), rowspan=2, fig=fig)
                image, _ = mne.viz.plot_topomap(
                    values,
                    pos=pos,
                    axes=ax,
                    show=False,
                    contours=0,
                    sphere=(0, 0, 0, 0.09),
                    extrapolate='box',
                    cmap=cmap,
                    vlim=(shared_min, shared_max),
                )
                images.append(image)
                band_title = 'ALL (1-40Hz)' if band == 'all' else band.upper()
                ax.set_title(band_title, fontsize=12, fontweight='bold')
                for channel, channel_pos in zip(self.selected_channels, pos):
                    ax.text(
                        channel_pos[0],
                        channel_pos[1],
                        channel,
                        ha='center',
                        va='center',
                        fontsize=7,
                        fontweight='bold',
                    )

            if images:
                cbar_ax = fig.add_axes([0.91, 0.58, 0.014, 0.24])
                colorbar = fig.colorbar(images[0], cax=cbar_ax, orientation='vertical')
                colorbar.ax.tick_params(labelsize=8)

            ax_ssd = plt.subplot2grid((grid_rows, grid_cols), (3, 0), rowspan=2, colspan=grid_cols, fig=fig)
            ssd_curve = (
                subject_frequency
                .groupby('frequency_hz', as_index=False)['mean_saliency_ssd']
                .mean()
                .sort_values('frequency_hz')
            )
            y = ssd_curve['mean_saliency_ssd'].to_numpy()
            ax_ssd.plot(
                ssd_curve['frequency_hz'],
                y,
                linewidth=2.2,
                color='tab:red',
            )
            for x_tick in [4, 8, 13, 30]:
                ax_ssd.axvline(x=x_tick, color='0.55', linestyle='--', linewidth=0.9, alpha=0.7)
            ax_ssd.set_title('Subject SSD', fontsize=15, fontweight='bold', pad=10)
            ax_ssd.set_xlabel('Frequency (Hz)')
            ax_ssd.set_ylabel('Mean saliency SSD')
            ax_ssd.set_xlim(0, min(40, self.sfreq / 2))
            ax_ssd.set_ylim(0, global_ssd_max * 1.05)
            ax_ssd.ticklabel_format(axis='y', style='sci', scilimits=(-2, 2))

            fig.suptitle(
                f'{model_label} {variant_name} {class_name} {subject_id}',
                fontsize=18,
                fontweight='bold',
                y=0.97,
            )
            fig.subplots_adjust(hspace=0.42, wspace=0.25, top=0.88, bottom=0.08, right=0.88)
            safe_subject_id = str(subject_id).replace('/', '_').replace('\\', '_')
            fig.savefig(
                output_dir / f'{model_label}_{variant_name}_{class_name}_{safe_subject_id}_summary.png',
                dpi=180,
            )
            plt.close(fig)

    def get_topomap_positions(self):
        montage = mne.channels.make_standard_montage('standard_1020')
        positions = montage.get_positions()['ch_pos']
        missing_channels = [channel for channel in self.selected_channels if channel not in positions]
        if missing_channels:
            return None, missing_channels
        return np.array([positions[channel][:2] for channel in self.selected_channels]), []

    def topomap_style(self, values, variant_name):
        if variant_name == 'signed_normalized':
            return 'RdBu_r', -1.0, 1.0
        if variant_name == 'absolute_normalized':
            return 'Reds', 0.0, 1.0

        vmin = min(value.min() for value in values)
        vmax = max(value.max() for value in values)
        cmap = 'Reds'
        if variant_name.startswith('signed'):
            max_abs = max(abs(vmin), abs(vmax))
            vmin, vmax = -max_abs, max_abs
            cmap = 'RdBu_r'
        elif variant_name.startswith('absolute'):
            vmin = 0.0
            if vmax == 0:
                vmax = 0.01
        elif vmin == vmax:
            vmin -= 0.01
            vmax += 0.01
        return cmap, vmin, vmax

    def plot_combined_group_report(self, frequency_bin_df, channel_frequency_df, output_dir, model_label, variant_name):
        if frequency_bin_df.empty or channel_frequency_df.empty:
            return
        output_dir.mkdir(parents=True, exist_ok=True)
        pos, missing_channels = self.get_topomap_positions()
        if missing_channels:
            print(f'Skip combined report; channels not found in standard_1020: {missing_channels}')
            return

        class_order = [label for label in ['Control', 'ASD'] if label in set(channel_frequency_df['class_name'])]
        if not class_order:
            return

        band_values = {}
        for band in self.freq_bands:
            band_df = channel_frequency_df[channel_frequency_df['band'] == band]
            if band_df.empty:
                continue
            class_values = {}
            for class_name in class_order:
                values = (
                    band_df[band_df['class_name'] == class_name]
                    .groupby('channel')['mean_band_saliency']
                    .mean()
                    .reindex(self.selected_channels)
                )
                if not values.isna().any():
                    class_values[class_name] = values.to_numpy()
            if class_values:
                band_values[band] = class_values
        if not band_values:
            return

        n_bands = len(band_values)
        fig = plt.figure(figsize=(4.1 * n_bands + 1.5, 14), facecolor='white')
        grid_rows = 9
        grid_cols = n_bands
        clean_name = model_label.split('_v')[0].replace('AlanMultiBranch', 'MultiBranch')
        fig.suptitle(f'XAI Report: {clean_name} ({variant_name})', fontsize=24, fontweight='bold', y=0.97)

        for col_idx, (band, class_values) in enumerate(band_values.items()):
            cmap, vmin, vmax = self.topomap_style(list(class_values.values()), variant_name)
            last_im = None
            last_ax = None
            for row_idx, class_name in enumerate(class_order):
                ax = plt.subplot2grid((grid_rows, grid_cols), (row_idx * 2, col_idx), rowspan=2, fig=fig)
                last_ax = ax
                if class_name not in class_values:
                    ax.text(0.5, 0.5, f'No {class_name}\nData', ha='center', va='center', transform=ax.transAxes)
                    ax.set_axis_off()
                    continue
                im, _ = mne.viz.plot_topomap(
                    class_values[class_name],
                    pos=pos,
                    axes=ax,
                    show=False,
                    cmap=cmap,
                    contours=0,
                    sphere=(0, 0, 0, 0.09),
                    extrapolate='box',
                    vlim=(vmin, vmax),
                )
                last_im = im
                for channel, channel_pos in zip(self.selected_channels, pos):
                    ax.text(channel_pos[0], channel_pos[1], channel, ha='center', va='center', fontsize=8)
                if row_idx == 0:
                    band_title = 'ALL (1-40Hz)' if band == 'all' else band.upper()
                    ax.set_title(band_title, fontsize=14, fontweight='bold', pad=8)
                if col_idx == 0:
                    ax.annotate(
                        class_name,
                        xy=(-0.24, 0.5),
                        xycoords='axes fraction',
                        rotation=90,
                        va='center',
                        ha='center',
                        fontsize=16,
                        fontweight='bold',
                    )
            if last_im is not None and last_ax is not None:
                topo_pos = last_ax.get_position()
                cbar_ax = fig.add_axes([topo_pos.x0, topo_pos.y0 - 0.018, topo_pos.width, 0.012])
                colorbar = fig.colorbar(last_im, cax=cbar_ax, orientation='horizontal')
                colorbar.ax.tick_params(labelsize=8)

        ax_ssd = plt.subplot2grid((grid_rows, grid_cols), (5, 0), rowspan=3, colspan=grid_cols, fig=fig)
        colors = {'ASD': '#1f77b4', 'Control': '#ff7f0e'}
        for class_name in ['ASD', 'Control']:
            class_df = frequency_bin_df[frequency_bin_df['class_name'] == class_name]
            if class_df.empty:
                continue
            curve = (
                class_df
                .groupby('frequency_hz', as_index=False)['mean_saliency_ssd']
                .mean()
                .sort_values('frequency_hz')
            )
            y = curve['mean_saliency_ssd'].to_numpy()
            ax_ssd.plot(curve['frequency_hz'], y, label=class_name, color=colors.get(class_name), linewidth=3)
        for x_tick in [4, 8, 13, 30]:
            ax_ssd.axvline(x=x_tick, color='0.55', linestyle='--', linewidth=1.5, alpha=0.8)
        ax_ssd.set_title('Saliency SSD', fontsize=18, fontweight='bold', pad=12)
        ax_ssd.set_xlabel('Frequency (Hz)', fontsize=14)
        ax_ssd.set_ylabel('Mean saliency SSD', fontsize=14)
        ax_ssd.set_xlim(0, min(40, self.sfreq / 2))
        ax_ssd.ticklabel_format(axis='y', style='sci', scilimits=(-2, 2))
        ax_ssd.legend(fontsize=12, loc='upper right')
        ax_ssd.grid(False)

        fig.subplots_adjust(hspace=0.18, wspace=0.28, top=0.92, bottom=0.06)
        fig.savefig(output_dir / f'{model_label}_{variant_name}_combined_xai_report.png', dpi=200, bbox_inches='tight')
        plt.close(fig)

    def plot_subject_comparison_reports(self, frequency_bin_df, channel_frequency_df, output_dir, model_label, variant_name):
        if frequency_bin_df.empty or channel_frequency_df.empty:
            return
        output_dir.mkdir(parents=True, exist_ok=True)
        pos, missing_channels = self.get_topomap_positions()
        if missing_channels:
            print(f'Skip subject comparison report; channels not found in standard_1020: {missing_channels}')
            return

        global_topomap_values = [channel_frequency_df['mean_band_saliency'].to_numpy()]
        cmap, global_vmin, global_vmax = self.topomap_style(global_topomap_values, variant_name)
        global_ssd_max = frequency_bin_df['mean_saliency_ssd'].max()
        if not np.isfinite(global_ssd_max) or global_ssd_max <= 0:
            global_ssd_max = 1.0

        for class_name in sorted(channel_frequency_df['class_name'].dropna().unique()):
            class_cf = channel_frequency_df[channel_frequency_df['class_name'] == class_name]
            class_freq = frequency_bin_df[frequency_bin_df['class_name'] == class_name]
            subjects = sorted(class_cf['subject_id'].dropna().unique())
            if not subjects:
                continue

            band_values_by_subject = {}
            for subject_id in subjects:
                subject_df = class_cf[class_cf['subject_id'] == subject_id]
                subject_values = {}
                for band in self.freq_bands:
                    band_df = subject_df[subject_df['band'] == band]
                    if band_df.empty:
                        continue
                    values = (
                        band_df
                        .groupby('channel')['mean_band_saliency']
                        .mean()
                        .reindex(self.selected_channels)
                    )
                    if not values.isna().any():
                        subject_values[band] = values.to_numpy()
                if subject_values:
                    band_values_by_subject[subject_id] = subject_values
            if not band_values_by_subject:
                continue

            n_subjects = len(band_values_by_subject)
            n_bands = len(self.freq_bands)
            fig_height = max(8, 2.5 * n_subjects + 4.5)
            fig = plt.figure(figsize=(3.3 * n_bands + 1.4, fig_height), facecolor='white')
            grid_rows = n_subjects + 4
            grid_cols = n_bands
            fig.suptitle(
                f'{model_label} {variant_name} {class_name} subject comparison',
                fontsize=20,
                fontweight='bold',
                y=0.985,
            )

            last_im = None

            for col_idx, band in enumerate(self.freq_bands):
                all_band_values = [
                    subject_values[band]
                    for subject_values in band_values_by_subject.values()
                    if band in subject_values
                ]
                if not all_band_values:
                    continue
                for row_idx, (subject_id, subject_values) in enumerate(band_values_by_subject.items()):
                    ax = plt.subplot2grid((grid_rows, grid_cols), (row_idx, col_idx), fig=fig)
                    if band not in subject_values:
                        ax.set_axis_off()
                        continue
                    im, _ = mne.viz.plot_topomap(
                        subject_values[band],
                        pos=pos,
                        axes=ax,
                        show=False,
                        cmap=cmap,
                        contours=0,
                        sphere=(0, 0, 0, 0.09),
                        extrapolate='box',
                        vlim=(global_vmin, global_vmax),
                    )
                    last_im = im
                    for channel, channel_pos in zip(self.selected_channels, pos):
                        ax.text(
                            channel_pos[0],
                            channel_pos[1],
                            channel,
                            ha='center',
                            va='center',
                            fontsize=7,
                            fontweight='bold',
                        )
                    if row_idx == 0:
                        band_title = 'ALL (1-40Hz)' if band == 'all' else band.upper()
                        ax.set_title(band_title, fontsize=11, fontweight='bold')
                    if col_idx == 0:
                        ax.annotate(
                            str(subject_id),
                            xy=(-0.2, 0.5),
                            xycoords='axes fraction',
                            va='center',
                            ha='center',
                            fontsize=11,
                            fontweight='bold',
                        )

            if last_im is not None:
                cbar_ax = fig.add_axes([0.91, 0.52, 0.014, 0.34])
                colorbar = fig.colorbar(last_im, cax=cbar_ax, orientation='vertical')
                colorbar.ax.tick_params(labelsize=8)

            ax_ssd = plt.subplot2grid(
                (grid_rows, grid_cols),
                (n_subjects + 1, 0),
                rowspan=3,
                colspan=grid_cols,
                fig=fig,
            )
            for subject_id in band_values_by_subject:
                subject_freq = class_freq[class_freq['subject_id'] == subject_id]
                curve = (
                    subject_freq
                    .groupby('frequency_hz', as_index=False)['mean_saliency_ssd']
                    .mean()
                    .sort_values('frequency_hz')
                )
                if curve.empty:
                    continue
                y = curve['mean_saliency_ssd'].to_numpy()
                ax_ssd.plot(curve['frequency_hz'], y, linewidth=1.3, alpha=0.75, label=str(subject_id))
            for x_tick in [4, 8, 13, 30]:
                ax_ssd.axvline(x=x_tick, color='0.55', linestyle='--', linewidth=0.9, alpha=0.7)
            ax_ssd.set_title('Subject SSD overlay', fontsize=16, fontweight='bold', pad=12)
            ax_ssd.set_xlabel('Frequency (Hz)')
            ax_ssd.set_ylabel('Mean saliency SSD')
            ax_ssd.set_xlim(0, min(40, self.sfreq / 2))
            ax_ssd.set_ylim(0, global_ssd_max * 1.05)
            ax_ssd.ticklabel_format(axis='y', style='sci', scilimits=(-2, 2))
            ax_ssd.legend(fontsize=8, loc='upper right', ncol=min(4, max(1, len(band_values_by_subject))))

            fig.subplots_adjust(hspace=0.28, wspace=0.25, top=0.94, bottom=0.06, right=0.88)
            safe_class_name = str(class_name).replace('/', '_').replace('\\', '_')
            fig.savefig(
                output_dir / f'{model_label}_{variant_name}_{safe_class_name}_subject_comparison.png',
                dpi=180,
                bbox_inches='tight',
            )
            plt.close(fig)
