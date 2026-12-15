import os
import mne
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import scipy.signal
import pandas as pd

from models import *
from func import *

mne.set_log_level(verbose=0)

# NumPy renamed trapz to trapezoid.  Keep compatibility with both old and
# new environments instead of requiring a specific NumPy version.
_trapezoid = getattr(np, 'trapezoid', None)
if _trapezoid is None:
    _trapezoid = np.trapz

class Interpretation:
    def __init__(self, args):
        self.rootpath = os.path.join(args.savepath, 'xai')
        self.sfreq = args.sfreq
        self.attribution_target = getattr(args, 'attribution_target', 1)
        os.makedirs(self.rootpath, exist_ok=True)
    
    @staticmethod
    def _write_excel_sheets(workbook_path, sheets):
        """Create/update named worksheets without removing unrelated XAI sheets."""
        writer_kwargs = {}
        if os.path.exists(workbook_path):
            writer_kwargs = {'mode': 'a', 'if_sheet_exists': 'replace', 'engine': 'openpyxl'}
        with pd.ExcelWriter(workbook_path, **writer_kwargs) as writer:
            for sheet_name, dataframe in sheets.items():
                dataframe.to_excel(writer, sheet_name=sheet_name, index=False)

    def plot_psd(self, model_name, gradient, limit=40, normalization_mode='global'):
        """Export PSD from both raw signed and absolute-gradient inputs."""
        # Keep the exact PSD normalization used by the original implementation
        # as a separate, explicitly labelled output.
        self._plot_original_psd(
            model_name, gradient, limit, normalization_mode,
            representation='signed_gradient'
        )
        self._plot_original_psd(
            model_name, gradient, limit, normalization_mode,
            representation='absolute_gradient'
        )
        self._plot_one_psd(
            model_name, gradient, limit, normalization_mode,
            representation='raw_gradient', transform=lambda values: values
        )
        self._plot_one_psd(
            model_name, gradient, limit, normalization_mode,
            representation='absolute_gradient_envelope', transform=np.abs
        )

    def _plot_one_psd(self, model_name, gradient, limit, normalization_mode,
                      representation, transform):
        classes = ['Control', 'ASD']
        limit_freq = int(self.sfreq // 2) if limit is None else limit
        available_indices = [idx for idx in range(len(classes)) if idx in gradient and len(gradient[idx]) > 0]
        if not available_indices:
            print(f"Warning: No valid gradients found for {model_name}. Skipping PSD plot.")
            return

        fig, ax = plt.subplots(figsize=(18, 5))
        csv_data = {"Frequency_Hz": []}
        for idx in available_indices:
            class_name = classes[idx]
            freqs, psds = [], []
            for subject_gradient in gradient[idx]:
                f, p = scipy.signal.welch(
                    transform(np.asarray(subject_gradient)), self.sfreq,
                    nperseg=int(self.sfreq),
                    noverlap=int(self.sfreq // 2)
                )
                freqs.append(f)
                psds.append(np.mean(p, axis=(0, 1)))

            frequency_mask = (freqs[0] >= 0.5) & (freqs[0] <= limit_freq)
            f_axis = freqs[0][frequency_mask]
            if len(csv_data["Frequency_Hz"]) == 0:
                csv_data["Frequency_Hz"] = f_axis

            raw_values, relative_values, minmax_values = [], [], []
            for psd in psds:
                tmp_data = psd[frequency_mask]
                raw_values.append(tmp_data)
                total_power = _trapezoid(tmp_data, f_axis)
                relative_values.append(tmp_data / (total_power + 1e-12))
                minmax_values.append(
                    (tmp_data - tmp_data.min()) /
                    (tmp_data.max() - tmp_data.min() + 1e-12)
                )

            if relative_values:
                raw_avg = np.mean(raw_values, axis=0)
                relative_avg = np.mean(relative_values, axis=0)
                minmax_avg = np.mean(minmax_values, axis=0)
                csv_data[f"{class_name}_RawPSD"] = raw_avg
                csv_data[f"{class_name}_RelativePSD"] = relative_avg
                csv_data[f"{class_name}_OriginalMinMaxPSD"] = minmax_avg
                ax.plot(f_axis, relative_avg, linewidth=5, label=class_name)

        if len(csv_data) > 1:
            df = pd.DataFrame(csv_data)
            folder_name = 'global_zscore' if normalization_mode == 'global' else 'channel_wise_zscore'
            spectral_dir = os.path.join(
                self.rootpath, folder_name, 'relative_psd', representation, 'psd'
            )
            os.makedirs(spectral_dir, exist_ok=True)
            csv_path = os.path.join(spectral_dir, f'{model_name}_{representation}_psd_values.csv')
            df.to_csv(csv_path, index=False)
            print(f"PSD numerical data exported to: {csv_path}")
            workbook_path = os.path.join(self.rootpath, folder_name, f'{model_name}_xai_values.xlsx')
            sheet_name = 'PSD_RawGradient' if representation == 'raw_gradient' else 'PSD_AbsGradient'
            self._write_excel_sheets(workbook_path, {sheet_name: df})

        ax.set_xlim([0.5, limit_freq])
        ax.set_xticks(np.arange(0, limit_freq + 1, 5))
        ax.set_xlabel("Frequency [Hz]", labelpad=10, fontsize=26)
        ax.set_ylabel("Normalized SSD", labelpad=10, fontsize=26)
        ax.set_title(f"{model_name} Saliency SSD", fontsize=30, pad=25, fontweight='bold')
        ax.tick_params(axis='both', labelsize=24)
        ax.legend(fontsize=14, loc='upper right')
        for x_tick in [4, 8, 12, 30]:
            ax.axvline(x=x_tick, color=(0.5, 0.5, 0.5), linestyle='--', linewidth=1.7)
        plt.tight_layout()
        plt.savefig(os.path.join(spectral_dir, f'{model_name}_{representation}_relative_psd.png'))
        plt.close()

    def _plot_original_psd(self, model_name, gradient, limit=40,
                           normalization_mode='global',
                           representation='absolute_gradient'):
        """Reproduce the original subject-wise Min-Max saliency PSD design."""
        classes = ['Control', 'ASD']
        limit_freq = int(self.sfreq // 2) if limit is None else int(limit)
        available = [idx for idx in range(len(classes))
                     if idx in gradient and len(gradient[idx]) > 0]
        if not available:
            return

        folder_name = 'global_zscore' if normalization_mode == 'global' else 'channel_wise_zscore'
        if representation not in {'signed_gradient', 'absolute_gradient'}:
            raise ValueError(f'Unsupported original representation: {representation}')
        output_dir = os.path.join(self.rootpath, folder_name,
                                  'original_normalization', representation, 'psd')
        os.makedirs(output_dir, exist_ok=True)
        fig, ax = plt.subplots(figsize=(18, 5))
        csv_data = {'Frequency_Hz': []}

        for class_idx in available:
            class_name = classes[class_idx]
            normalized = []
            f_axis = None
            for subject_gradient in gradient[class_idx]:
                gradient_values = np.asarray(subject_gradient)
                analysis_gradient = (
                    np.abs(gradient_values)
                    if representation == 'absolute_gradient'
                    else gradient_values
                )
                f, p = scipy.signal.welch(
                    analysis_gradient, self.sfreq,
                    nperseg=int(self.sfreq), noverlap=int(self.sfreq // 2)
                )
                psd = np.mean(np.mean(p, axis=0), axis=0)
                # This index-based slice intentionally matches the old code.
                tmp_data = psd[:limit_freq]
                f_axis = f[:limit_freq]
                value_range = tmp_data.max() - tmp_data.min()
                if value_range != 0:
                    normalized.append((tmp_data - tmp_data.min()) / value_range)
            if normalized:
                class_mean = np.mean(normalized, axis=0)
                if len(csv_data['Frequency_Hz']) == 0:
                    csv_data['Frequency_Hz'] = f_axis
                csv_data[f'{class_name}_OriginalMinMaxPSD'] = class_mean
                ax.semilogy(f_axis, class_mean, linewidth=5, label=class_name)

        if len(csv_data) <= 1:
            plt.close(fig)
            return
        original_psd_df = pd.DataFrame(csv_data)
        original_psd_df.to_csv(
            os.path.join(output_dir, f'{model_name}_original_{representation}_psd_values.csv'), index=False
        )
        workbook_path = os.path.join(
            self.rootpath, folder_name, f'{model_name}_xai_values.xlsx'
        )
        sheet_name = ('Original_PSD_Signed' if representation == 'signed_gradient'
                      else 'Original_PSD_Absolute')
        self._write_excel_sheets(workbook_path, {sheet_name: original_psd_df})
        ax.set_xlim([0, limit_freq])
        ax.set_xticks(np.arange(0, limit_freq + 1, 5))
        ax.set_xlabel('Frequency [Hz]', labelpad=10, fontsize=26)
        ax.set_ylabel('Normalized SSD', labelpad=10, fontsize=26)
        ax.set_title(f'{model_name} Saliency SSD', fontsize=30,
                     pad=25, fontweight='bold')
        ax.tick_params(axis='both', labelsize=24)
        ax.legend(fontsize=14, loc='upper right')
        for x_tick in [4, 8, 12, 30]:
            ax.axvline(x=x_tick, color=(0.5, 0.5, 0.5),
                       linestyle='--', linewidth=1.7)
        plt.tight_layout()
        plt.savefig(os.path.join(
            output_dir, f'{model_name}_original_{representation}_psd.png'
        ))
        plt.close(fig)

    def plot_psd_topo(self, model_name, gradient, freq_bands, xai_used_channel, show_channel,
                      input_signal=None, normalization_mode='global'):
        """
        繪製不同頻段的腦地形圖 (Topomaps) 並匯出各通道貢獻值。
        """
        # Signed band attribution needs the aligned EEG input.  When supplied,
        # create both signed and absolute band topographies.  The legacy PSD
        # topography remains available when input_signal is omitted.
        if input_signal is not None:
            self._export_original_band_topos(
                model_name, gradient, freq_bands, xai_used_channel,
                show_channel, normalization_mode, representation='signed_gradient'
            )
            self._export_original_band_topos(
                model_name, gradient, freq_bands, xai_used_channel,
                show_channel, normalization_mode, representation='absolute_gradient'
            )
            return self.plot_channel_band_topos(
                model_name, gradient, input_signal, freq_bands,
                xai_used_channel, show_channel, normalization_mode
            )

        # 1. 安全檢查
        classes = ['Control', 'ASD']
        available_indices = [idx for idx in range(len(classes)) if idx in gradient and len(gradient[idx]) > 0]
        
        if not available_indices:
            print(f"⚠️ Warning: No valid gradients found for {model_name}. Skipping Topomap plot.")
            return

        # 2. 建立標準 10-20 導聯位置
        montage = mne.channels.make_standard_montage('standard_1020')
        # 獲取座標並輕微調整以優化顯示
        xai_ch_pos = np.array([montage.get_positions()['ch_pos'][ch] for ch in xai_used_channel])
        show_ch_pos = np.array([montage.get_positions()['ch_pos'][ch] for ch in show_channel])
        xai_ch_pos[:, 1] += 0.01
        show_ch_pos[:, 1] += 0.01

        freq_range = {'delta': [0, 4], 'theta': [4, 8], 'alpha': [8, 12], 'beta': [12, 30], 'gamma': [30, 40], 'all': [0, 40]}

        classes_psd = {}

        # 3. 計算頻譜空間分佈
        for idx in available_indices:
            class_name = classes[idx]
            psds = []
            for subject_gradient in gradient[idx]:
                f, p = scipy.signal.welch(subject_gradient, self.sfreq, nperseg=int(self.sfreq), noverlap=int(self.sfreq // 2)) 
                psds.append(np.mean(abs(p), axis=0)) 
            
            psd_norm = []
            for psd in psds:
                subject_psd = psd[:, :40]
                if subject_psd.max() - subject_psd.min() != 0:
                    psd_norm.append((subject_psd - subject_psd.min()) / (subject_psd.max() - subject_psd.min()))
            
            if psd_norm:
                classes_psd[class_name] = np.mean(np.array(psd_norm), axis=0)

        # 4. 匯出通道貢獻度至 CSV
        topo_csv_list = []
        for class_name, psd_matrix in classes_psd.items():
            for ch_idx, ch_name in enumerate(xai_used_channel):
                row = {"Class": class_name, "Channel": ch_name}
                for band, (low, high) in freq_range.items():
                    low_idx = min(low, psd_matrix.shape[1]-1)
                    high_idx = min(high, psd_matrix.shape[1])
                    row[band] = np.mean(psd_matrix[ch_idx, low_idx:high_idx])
                topo_csv_list.append(row)
        
        if topo_csv_list:
            df_topo = pd.DataFrame(topo_csv_list)
            topo_csv_path = os.path.join(self.rootpath, f'{model_name}_topo_values.csv')
            df_topo.to_csv(topo_csv_path, index=False)
            print(f"📊 Topo numerical values exported to: {topo_csv_path}")

        # 5. 繪製地形圖
        rows = 1
        cols = len(available_indices)
        
        for freq_bd in freq_bands:
            # 獲取所有類別中的最大最小值以統一顏色標尺 (Colorbar)
            min_max_val = [float('inf'), float('-inf')]
            for class_name in classes_psd.keys():
                freq_subband = np.mean(classes_psd[class_name][:, freq_range[freq_bd][0]:freq_range[freq_bd][1]], axis=1)
                min_max_val[1] = max(min_max_val[1], freq_subband.max())
                min_max_val[0] = min(min_max_val[0], freq_subband.min())

            plt.figure(figsize=(10 * cols, 8))
            ims, axs = [], []

            for sub_idx, idx in enumerate(available_indices):
                class_name = classes[idx]
                subband_psd = np.mean(classes_psd[class_name][:, freq_range[freq_bd][0]:freq_range[freq_bd][1]], axis=1)

                ax = plt.subplot(rows, cols, sub_idx + 1)
                axs.append(ax)

                kwargs = {
                    'pos': xai_ch_pos[:, 0:2], 'ch_type': 'eeg', 'sensors': False, 'axes': ax, 
                    'show': False, 'outlines': 'head', 'sphere': (0.0, 0.0, 0.0, 0.12), 'extrapolate': 'box'
                }
                
                im, _ = mne.viz.plot_topomap(
                    data=subband_psd, cmap='Reds', 
                    vlim=(min_max_val[0], min_max_val[1]), **kwargs
                )
                ims.append(im)

                plt.title(f"{class_name} {freq_bd.capitalize()}", fontsize=28, pad=20, fontweight='bold')
                
                # 標註通道名稱
                for name_idx, ch in enumerate(show_ch_pos):
                    ax.text(ch[0], ch[1], show_channel[name_idx], ha='center', va='center', fontsize=20, color='black')

            # 共享顏色標尺
            cbar = plt.colorbar(ims[0], ax=axs, orientation='vertical', shrink=0.6)
            cbar.ax.tick_params(labelsize=18)
            
            save_fn = os.path.join(self.rootpath, f'{model_name}_topo_{freq_bd}.png')
            plt.savefig(save_fn, dpi=200)
            plt.close()

    def _export_original_band_topos(self, model_name, gradient, freq_bands,
                                    xai_used_channel, show_channel,
                                    normalization_mode='global',
                                    representation='absolute_gradient'):
        """Reproduce the original global channel-frequency Min-Max band topo."""
        classes = ['Control', 'ASD']
        available = [idx for idx in range(len(classes))
                     if idx in gradient and len(gradient[idx]) > 0]
        if not available:
            return
        folder_name = 'global_zscore' if normalization_mode == 'global' else 'channel_wise_zscore'
        if representation not in {'signed_gradient', 'absolute_gradient'}:
            raise ValueError(f'Unsupported original representation: {representation}')
        output_dir = os.path.join(self.rootpath, folder_name,
                                  'original_normalization', representation, 'band_topo')
        os.makedirs(output_dir, exist_ok=True)
        montage = mne.channels.make_standard_montage('standard_1020')
        xai_ch_pos = np.array([montage.get_positions()['ch_pos'][ch]
                               for ch in xai_used_channel])
        show_ch_pos = np.array([montage.get_positions()['ch_pos'][ch]
                                for ch in show_channel])
        xai_ch_pos[:, 1] += 0.01
        show_ch_pos[:, 1] += 0.01
        frequency_ranges = {
            'delta': (0, 4), 'theta': (4, 8), 'alpha': (8, 12),
            'beta': (12, 30), 'gamma': (30, 40), 'all': (0, 40)
        }
        requested = [band.lower() for band in freq_bands]
        class_psd = {}
        rows = []

        for class_idx in available:
            class_name = classes[class_idx]
            normalized_blocks = []
            for subject_gradient in gradient[class_idx]:
                gradient_values = np.asarray(subject_gradient)
                analysis_gradient = (
                    np.abs(gradient_values)
                    if representation == 'absolute_gradient'
                    else gradient_values
                )
                _, power = scipy.signal.welch(
                    analysis_gradient, self.sfreq,
                    nperseg=int(self.sfreq), noverlap=int(self.sfreq // 2)
                )
                subject_psd = np.mean(power, axis=0)[:, :40]
                value_range = subject_psd.max() - subject_psd.min()
                if value_range != 0:
                    normalized_blocks.append(
                        (subject_psd - subject_psd.min()) / value_range
                    )
            if not normalized_blocks:
                continue
            class_psd[class_name] = np.mean(normalized_blocks, axis=0)
            for channel_idx, channel in enumerate(xai_used_channel):
                row = {'Class': class_name, 'Channel': channel}
                for band, (low, high) in frequency_ranges.items():
                    upper = min(high, class_psd[class_name].shape[1])
                    lower = min(low, max(upper - 1, 0))
                    row[band] = np.mean(class_psd[class_name][channel_idx, lower:upper])
                rows.append(row)

        if not class_psd:
            return
        original_topo_df = pd.DataFrame(rows)
        original_topo_df.to_csv(
            os.path.join(
                output_dir, f'{model_name}_original_{representation}_topo_values.csv'
            ), index=False
        )
        workbook_path = os.path.join(
            self.rootpath, folder_name, f'{model_name}_xai_values.xlsx'
        )
        sheet_name = ('Original_Topo_Signed' if representation == 'signed_gradient'
                      else 'Original_Topo_Absolute')
        self._write_excel_sheets(workbook_path, {sheet_name: original_topo_df})
        for band in requested:
            if band not in frequency_ranges:
                continue
            low, high = frequency_ranges[band]
            plot_classes = [name for name in classes if name in class_psd]
            band_values = {
                name: np.mean(class_psd[name][:, low:min(high, class_psd[name].shape[1])], axis=1)
                for name in plot_classes
            }
            shared_min = min(np.min(values) for values in band_values.values())
            shared_max = max(np.max(values) for values in band_values.values())
            fig, axes = plt.subplots(1, len(plot_classes),
                                     figsize=(10 * len(plot_classes), 8))
            axes = np.atleast_1d(axes)
            images = []
            for ax, class_name in zip(axes, plot_classes):
                im, _ = mne.viz.plot_topomap(
                    band_values[class_name], pos=xai_ch_pos[:, :2], ch_type='eeg',
                    sensors=False, axes=ax, show=False, outlines='head',
                    sphere=(0, 0, 0, 0.12), extrapolate='box', cmap='Reds',
                    vlim=(shared_min, shared_max)
                )
                images.append(im)
                ax.set_title(f'{class_name} {band.capitalize()}',
                             fontsize=24, pad=20, fontweight='bold')
                for idx, position in enumerate(show_ch_pos):
                    ax.text(position[0], position[1], show_channel[idx],
                            ha='center', va='center', fontsize=16, color='black')
            fig.colorbar(images[0], ax=axes.tolist(), orientation='vertical', shrink=0.6)
            fig.savefig(os.path.join(
                output_dir, f'{model_name}_original_{representation}_{band}_topo.png'
            ),
                        dpi=200, bbox_inches='tight')
            plt.close(fig)

    @staticmethod
    def _normalize_signed(values):
        """Max-absolute normalization; preserves sign and maps to [-1, 1]."""
        scale = np.max(np.abs(values))
        return values / (scale + 1e-12)

    @staticmethod
    def _normalize_absolute(values):
        """Maximum normalization for non-negative values; maps to [0, 1]."""
        scale = np.max(values)
        return values / (scale + 1e-12)

    def _band_limited_signal(self, signal, low, high):
        """Band-pass the last axis while keeping epochs and channels intact."""
        nyquist = self.sfreq / 2.0
        low = max(float(low), 0.01)
        high = min(float(high), nyquist - 0.01)
        if low >= high:
            raise ValueError(f"Invalid frequency band {low}-{high} Hz for sfreq={self.sfreq}")
        sos = scipy.signal.butter(4, [low, high], btype='bandpass', fs=self.sfreq, output='sos')
        return scipy.signal.sosfiltfilt(sos, signal, axis=-1)

    def plot_channel_band_topos(self, model_name, gradient, input_signal, freq_bands,
                                xai_used_channel, show_channel,
                                normalization_mode='global'):
        """
        Plot signed and absolute channel-band attribution and export the exact
        raw/normalized values used for plotting.

        Signed band attribution = mean(signed_gradient * band-limited EEG).
        Absolute band attribution = mean(abs(signed_gradient * band-limited EEG)).
        """
        classes = ['Control', 'ASD']
        band_ranges = {
            'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 12),
            'beta': (12, 30), 'gamma': (30, 40), 'all': None
        }
        requested_bands = [band.lower() for band in freq_bands]
        unknown = sorted(set(requested_bands) - set(band_ranges))
        if unknown:
            raise ValueError(f"Unknown frequency bands: {unknown}")

        folder_name = 'global_zscore' if normalization_mode == 'global' else 'channel_wise_zscore'
        base_dir = os.path.join(self.rootpath, folder_name)
        output_dirs = {
            'raw_signed': os.path.join(base_dir, 'raw_attribution', 'signed', 'band_topo'),
            'raw_absolute': os.path.join(base_dir, 'raw_attribution', 'absolute', 'band_topo'),
            'rms_signed': os.path.join(base_dir, 'rms_adjusted_attribution', 'signed', 'band_topo'),
            'rms_absolute': os.path.join(base_dir, 'rms_adjusted_attribution', 'absolute', 'band_topo'),
        }
        for output_dir in output_dirs.values():
            os.makedirs(output_dir, exist_ok=True)

        montage = mne.channels.make_standard_montage('standard_1020')
        xai_ch_pos = np.array([montage.get_positions()['ch_pos'][ch] for ch in xai_used_channel])
        show_ch_pos = np.array([montage.get_positions()['ch_pos'][ch] for ch in show_channel])
        xai_ch_pos[:, 1] += 0.01
        show_ch_pos[:, 1] += 0.01

        rows = []
        class_values = {mode: {} for mode in output_dirs}
        for class_idx, class_name in enumerate(classes):
            if class_idx not in gradient or class_idx not in input_signal:
                continue
            gradient_blocks = gradient[class_idx]
            input_blocks = input_signal[class_idx]
            if len(gradient_blocks) != len(input_blocks):
                raise ValueError(f"Gradient/input block count mismatch for {class_name}")

            per_band_signed = {band: [] for band in requested_bands}
            per_band_absolute = {band: [] for band in requested_bands}
            per_band_raw_signed = {band: [] for band in requested_bands}
            per_band_raw_absolute = {band: [] for band in requested_bands}
            for block_idx, (grad_block, eeg_block) in enumerate(zip(gradient_blocks, input_blocks)):
                grad_block = np.asarray(grad_block)
                eeg_block = np.asarray(eeg_block)
                if grad_block.shape != eeg_block.shape:
                    raise ValueError(
                        f"Gradient/input shape mismatch for {class_name} block {block_idx}: "
                        f"{grad_block.shape} vs {eeg_block.shape}"
                    )
                block_metrics = {}
                for band in requested_bands:
                    band_eeg = eeg_block if band_ranges[band] is None else self._band_limited_signal(
                        eeg_block, *band_ranges[band]
                    )
                    contribution = grad_block * band_eeg
                    signed_raw = contribution.mean(axis=(0, 2))
                    absolute_raw = np.abs(contribution).mean(axis=(0, 2))
                    band_rms = np.sqrt(np.mean(np.square(band_eeg), axis=(0, 2)))
                    signed_adjusted = signed_raw / (band_rms + 1e-12)
                    absolute_adjusted = absolute_raw / (band_rms + 1e-12)
                    block_metrics[band] = {
                        'band_rms': band_rms,
                        'signed_raw': signed_raw,
                        'absolute_raw': absolute_raw,
                        'signed_adjusted': signed_adjusted,
                        'absolute_adjusted': absolute_adjusted
                    }

                # One shared normalization scale for this complete
                # Channel x Band block.  This preserves relative differences
                # between frequency bands instead of forcing every band to 1.
                signed_matrix = np.stack(
                    [block_metrics[band]['signed_adjusted'] for band in requested_bands], axis=0
                )
                absolute_matrix = np.stack(
                    [block_metrics[band]['absolute_adjusted'] for band in requested_bands], axis=0
                )
                signed_matrix_norm = self._normalize_signed(signed_matrix)
                absolute_matrix_norm = self._normalize_absolute(absolute_matrix)
                raw_signed_matrix = np.stack(
                    [block_metrics[band]['signed_raw'] for band in requested_bands], axis=0
                )
                raw_absolute_matrix = np.stack(
                    [block_metrics[band]['absolute_raw'] for band in requested_bands], axis=0
                )
                raw_signed_matrix_norm = self._normalize_signed(raw_signed_matrix)
                raw_absolute_matrix_norm = self._normalize_absolute(raw_absolute_matrix)

                for band_idx, band in enumerate(requested_bands):
                    metrics = block_metrics[band]
                    signed_norm = signed_matrix_norm[band_idx]
                    absolute_norm = absolute_matrix_norm[band_idx]
                    raw_signed_norm = raw_signed_matrix_norm[band_idx]
                    raw_absolute_norm = raw_absolute_matrix_norm[band_idx]
                    per_band_signed[band].append(signed_norm)
                    per_band_absolute[band].append(absolute_norm)
                    per_band_raw_signed[band].append(raw_signed_norm)
                    per_band_raw_absolute[band].append(raw_absolute_norm)
                    for ch_idx, channel in enumerate(xai_used_channel):
                        rows.append({
                            'AggregationLevel': 'Block', 'Class': class_name,
                            'Block': block_idx, 'Channel': channel, 'Band': band,
                            'BandRMS': metrics['band_rms'][ch_idx],
                            'SignedRawValue': metrics['signed_raw'][ch_idx],
                            'SignedRawNormalizedValue': raw_signed_norm[ch_idx],
                            'SignedEnergyAdjustedValue': metrics['signed_adjusted'][ch_idx],
                            'SignedNormalizedValue': signed_norm[ch_idx],
                            'AbsoluteRawValue': metrics['absolute_raw'][ch_idx],
                            'AbsoluteRawNormalizedValue': raw_absolute_norm[ch_idx],
                            'AbsoluteEnergyAdjustedValue': metrics['absolute_adjusted'][ch_idx],
                            'AbsoluteNormalizedValue': absolute_norm[ch_idx]
                        })

            for band in requested_bands:
                if per_band_signed[band]:
                    class_values['rms_signed'].setdefault(class_name, {})[band] = np.mean(
                        per_band_signed[band], axis=0
                    )
                    class_values['rms_absolute'].setdefault(class_name, {})[band] = np.mean(
                        per_band_absolute[band], axis=0
                    )
                    class_values['raw_signed'].setdefault(class_name, {})[band] = np.mean(
                        per_band_raw_signed[band], axis=0
                    )
                    class_values['raw_absolute'].setdefault(class_name, {})[band] = np.mean(
                        per_band_raw_absolute[band], axis=0
                    )

        if not rows:
            print(f"Warning: no aligned gradients/EEG inputs for {model_name}; skipping band topo export.")
            return pd.DataFrame()

        for value_mode, output_dir in output_dirs.items():
            available_classes = [name for name in classes if name in class_values[value_mode]]
            for band in requested_bands:
                plot_classes = [name for name in available_classes if band in class_values[value_mode][name]]
                if not plot_classes:
                    continue
                fig, axes = plt.subplots(1, len(plot_classes), figsize=(10 * len(plot_classes), 8))
                axes = np.atleast_1d(axes)
                images = []
                for ax, class_name in zip(axes, plot_classes):
                    values = class_values[value_mode][class_name][band]
                    if value_mode.endswith('signed'):
                        cmap, vlim = 'RdBu_r', (-1, 1)  # negative=blue, positive=red
                    else:
                        cmap, vlim = 'Reds', (0, 1)
                    im, _ = mne.viz.plot_topomap(
                        values, pos=xai_ch_pos[:, :2], ch_type='eeg', sensors=False,
                        axes=ax, show=False, outlines='head', sphere=(0, 0, 0, 0.12),
                        extrapolate='box', cmap=cmap, vlim=vlim
                    )
                    images.append(im)
                    ax.set_title(f"{class_name} {band.capitalize()}",
                                 fontsize=24, pad=20, fontweight='bold')
                    for name_idx, position in enumerate(show_ch_pos):
                        ax.text(position[0], position[1], show_channel[name_idx],
                                ha='center', va='center', fontsize=16, color='black')
                fig.colorbar(images[0], ax=axes.tolist(), orientation='vertical', shrink=0.6)
                save_path = os.path.join(output_dir, f'{model_name}_{value_mode}_{band}_topo.png')
                fig.savefig(save_path, dpi=200, bbox_inches='tight')
                plt.close(fig)

        values_df = pd.DataFrame(rows)
        numeric_columns = [
            'BandRMS', 'SignedRawValue', 'SignedRawNormalizedValue', 'SignedEnergyAdjustedValue',
            'SignedNormalizedValue', 'AbsoluteRawValue',
            'AbsoluteRawNormalizedValue', 'AbsoluteEnergyAdjustedValue', 'AbsoluteNormalizedValue'
        ]
        class_mean_df = (
            values_df.groupby(['Class', 'Channel', 'Band'], as_index=False)[numeric_columns]
            .mean()
        )
        class_mean_df.insert(0, 'AggregationLevel', 'ClassMean')
        class_mean_df.insert(2, 'Block', -1)
        values_df = pd.concat([values_df, class_mean_df], ignore_index=True)
        identity_columns = ['AggregationLevel', 'Class', 'Block', 'Channel', 'Band', 'BandRMS']
        raw_signed_columns = identity_columns + ['SignedRawValue', 'SignedRawNormalizedValue']
        raw_absolute_columns = identity_columns + ['AbsoluteRawValue', 'AbsoluteRawNormalizedValue']
        rms_signed_columns = identity_columns + ['SignedEnergyAdjustedValue', 'SignedNormalizedValue']
        rms_absolute_columns = identity_columns + ['AbsoluteEnergyAdjustedValue', 'AbsoluteNormalizedValue']
        csv_outputs = {
            'raw_signed': (raw_signed_columns, f'{model_name}_signed_raw_values.csv'),
            'raw_absolute': (raw_absolute_columns, f'{model_name}_absolute_raw_values.csv'),
            'rms_signed': (rms_signed_columns, f'{model_name}_signed_rms_adjusted_values.csv'),
            'rms_absolute': (rms_absolute_columns, f'{model_name}_absolute_rms_adjusted_values.csv'),
        }
        for mode, (columns, filename) in csv_outputs.items():
            values_df[columns].to_csv(os.path.join(output_dirs[mode], filename), index=False)

        workbook_path = os.path.join(base_dir, f'{model_name}_xai_values.xlsx')
        metadata = pd.DataFrame({
            'Field': ['Model', 'InputNormalization', 'AttributionTarget',
                      'BandAttribution', 'EnergyAdjustment',
                      'NormalizationScope', 'RawSignedNormalization', 'RawAbsoluteNormalization',
                      'RMSSignedNormalization', 'RMSAbsoluteNormalization',
                      'SignedColorMap', 'SignedColorLimits', 'PSDInputs', 'PSDNormalization',
                      'RelativeBandPowerDenominator'],
            'Value': [model_name, normalization_mode, self.attribution_target,
                      'gradient x band-limited EEG', 'divide each channel-band value by BandRMS',
                      'shared across all requested channels and bands within each block',
                      'max-absolute [-1, 1]', 'divide-by-maximum [0, 1]',
                      'max-absolute after RMS adjustment [-1, 1]',
                      'divide-by-maximum after RMS adjustment [0, 1]',
                      'RdBu_r (negative blue, positive red)', '[-1, 1]',
                      'raw signed gradient; absolute-gradient envelope',
                      'relative to integrated 0.5-40 Hz gradient power',
                      'total gradient power across all channels and 0.5-40 Hz']
        })
        self._write_excel_sheets(workbook_path, {
            'Metadata': metadata,
            'Raw_Signed': values_df[raw_signed_columns],
            'Raw_Absolute': values_df[raw_absolute_columns],
            'RMS_Adjusted_Signed': values_df[rms_signed_columns],
            'RMS_Adjusted_Absolute': values_df[rms_absolute_columns]
        })

        for representation, transform in [
            ('raw_gradient', lambda values: values),
            ('absolute_gradient_envelope', np.abs)
        ]:
            self._export_psd_band_power_topos(
                model_name, gradient, requested_bands, band_ranges,
                xai_used_channel, show_channel, xai_ch_pos, show_ch_pos,
                base_dir, workbook_path, representation, transform
            )

        print(f"Raw and RMS-adjusted topo values exported under: {base_dir}")
        print(f"XAI workbook exported to: {workbook_path}")
        return values_df

    def _export_psd_band_power_topos(self, model_name, gradient, requested_bands,
                                     band_ranges, xai_used_channel, show_channel,
                                     xai_ch_pos, show_ch_pos, base_dir, workbook_path,
                                     representation, transform):
        """Export non-negative raw and relative saliency-gradient band power."""
        classes = ['Control', 'ASD']
        output_dir = os.path.join(base_dir, 'relative_psd', representation, 'band_topo')
        os.makedirs(output_dir, exist_ok=True)
        rows = []
        class_band_values = {}

        for class_idx, class_name in enumerate(classes):
            if class_idx not in gradient or not gradient[class_idx]:
                continue
            band_values = {band: [] for band in requested_bands}
            for block_idx, grad_block in enumerate(gradient[class_idx]):
                frequencies, psd = scipy.signal.welch(
                    transform(np.asarray(grad_block)), fs=self.sfreq,
                    nperseg=int(self.sfreq), noverlap=int(self.sfreq // 2), axis=-1
                )
                subject_psd = np.mean(psd, axis=0)  # Channel x Frequency
                total_mask = (frequencies >= 0.5) & (frequencies < min(40.0, self.sfreq / 2.0))
                total_by_channel = _trapezoid(
                    subject_psd[:, total_mask], frequencies[total_mask], axis=1
                )
                total_power = np.sum(total_by_channel)

                for band in requested_bands:
                    if band_ranges[band] is None:
                        low, high = 0.0, min(40.0, self.sfreq / 2.0)
                    else:
                        low, high = band_ranges[band]
                    mask = (frequencies >= low) & (frequencies < high)
                    if not np.any(mask):
                        continue
                    raw_band = _trapezoid(subject_psd[:, mask], frequencies[mask], axis=1)
                    relative_band = raw_band / (total_power + 1e-12)
                    band_values[band].append(relative_band)
                    for ch_idx, channel in enumerate(xai_used_channel):
                        rows.append({
                            'AggregationLevel': 'Block', 'Class': class_name,
                            'Block': block_idx, 'Channel': channel, 'Band': band,
                            'RawBandPower': raw_band[ch_idx],
                            'RelativeBandPower': relative_band[ch_idx]
                        })

            class_band_values[class_name] = {
                band: np.mean(values, axis=0)
                for band, values in band_values.items() if values
            }

        if not rows:
            return

        shared_max = max(
            np.max(values)
            for class_data in class_band_values.values()
            for values in class_data.values()
        )
        for band in requested_bands:
            plot_classes = [
                class_name for class_name in classes
                if class_name in class_band_values and band in class_band_values[class_name]
            ]
            if not plot_classes:
                continue
            fig, axes = plt.subplots(1, len(plot_classes), figsize=(10 * len(plot_classes), 8))
            axes = np.atleast_1d(axes)
            images = []
            for ax, class_name in zip(axes, plot_classes):
                values = class_band_values[class_name][band]
                im, _ = mne.viz.plot_topomap(
                    values, pos=xai_ch_pos[:, :2], ch_type='eeg', sensors=False,
                    axes=ax, show=False, outlines='head', sphere=(0, 0, 0, 0.12),
                    extrapolate='box', cmap='Reds', vlim=(0, shared_max + 1e-12)
                )
                images.append(im)
                ax.set_title(f"{class_name} {band.capitalize()}",
                             fontsize=22, pad=20, fontweight='bold')
                for name_idx, position in enumerate(show_ch_pos):
                    ax.text(position[0], position[1], show_channel[name_idx],
                            ha='center', va='center', fontsize=16, color='black')
            fig.colorbar(images[0], ax=axes.tolist(), orientation='vertical', shrink=0.6)
            fig.savefig(
                os.path.join(output_dir, f'{model_name}_{representation}_relative_band_power_{band}_topo.png'),
                dpi=200, bbox_inches='tight'
            )
            plt.close(fig)

        band_power_df = pd.DataFrame(rows)
        band_power_numeric = ['RawBandPower', 'RelativeBandPower']
        band_power_mean_df = (
            band_power_df.groupby(['Class', 'Channel', 'Band'], as_index=False)[band_power_numeric]
            .mean()
        )
        band_power_mean_df.insert(0, 'AggregationLevel', 'ClassMean')
        band_power_mean_df.insert(2, 'Block', -1)
        band_power_df = pd.concat([band_power_df, band_power_mean_df], ignore_index=True)
        csv_path = os.path.join(output_dir, f'{model_name}_{representation}_band_power_values.csv')
        band_power_df.to_csv(csv_path, index=False)
        block_rows = band_power_df[band_power_df['AggregationLevel'] == 'Block']
        band_summary = (
            block_rows.groupby(['Class', 'Block', 'Band'], as_index=False)[band_power_numeric]
            .sum()
        )
        band_summary.insert(0, 'AggregationLevel', 'Block')
        class_band_summary = (
            band_summary.groupby(['Class', 'Band'], as_index=False)[band_power_numeric]
            .mean()
        )
        class_band_summary.insert(0, 'AggregationLevel', 'ClassMean')
        class_band_summary.insert(2, 'Block', -1)
        band_summary = pd.concat([band_summary, class_band_summary], ignore_index=True)
        summary_csv_path = os.path.join(output_dir, f'{model_name}_{representation}_band_summary.csv')
        band_summary.to_csv(summary_csv_path, index=False)
        if representation == 'raw_gradient':
            sheet_names = ('BandPower_RawGrad', 'BandSummary_RawGrad')
        else:
            sheet_names = ('BandPower_AbsGrad', 'BandSummary_AbsGrad')
        self._write_excel_sheets(workbook_path, {
            sheet_names[0]: band_power_df,
            sheet_names[1]: band_summary
        })
        print(f"PSD band-power values exported to: {csv_path}")
        print(f"PSD band summary exported to: {summary_csv_path}")
