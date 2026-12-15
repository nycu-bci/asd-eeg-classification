import math
from typing import Optional, Union, List, Tuple

import torch
from einops.layers.torch import Rearrange
from mne.utils import warn
from torch import nn

from models.braindecode.modules.attention import (
    CAT,
    CBAM,
    ECA,
    FCA,
    GCT,
    SRM,
    CATLite,
    EncNet,
    GatherExcite,
    GSoP,
    SqueezeAndExcitation,
)

from models.braindecode.modules.layers import Ensure4d

class AttentionBaseNet(nn.Module):
    def __init__(
        self,
        channels,          # 原廠/Wrapper 參數名：通道數
        samples,           # 原廠/Wrapper 參數名：時間點數
        n_classes=2,       # 原廠/Wrapper 參數名：類別數
        sfreq=125,         # 原廠/Wrapper 參數名：採樣頻率
        tsne=False,        # 原廠/Wrapper 參數名：t-SNE 旗標
        input_window_seconds=None,
        n_temporal_filters: int = 40,
        temp_filter_length_inp: int = 25,
        spatial_expansion: int = 1,
        pool_length_inp: int = 75,
        pool_stride_inp: int = 15,
        drop_prob_inp: float = 0.5,
        ch_dim: int = 16,
        temp_filter_length: int = 15,
        pool_length: int = 8,
        pool_stride: int = 8,
        drop_prob_attn: float = 0.5,
        attention_mode: Optional[str] = None,
        reduction_rate: int = 4,
        use_mlp: bool = False,
        freq_idx: int = 0,
        n_codewords: int = 4,
        kernel_size: int = 9,
        activation: type[nn.Module] = nn.ELU,
        extra_params: bool = False,
    ):
        super().__init__()
        self.n_times = samples
        self.n_chans = channels
        self.channels = channels
        self.n_outputs = n_classes
        self.sfreq = sfreq
        self.tsne = tsne  # 儲存 tsne 狀態

        min_n_times_required = self._get_min_n_times(
            pool_length_inp, pool_stride_inp, pool_length
        )

        if self.n_times < min_n_times_required:
            scaling_factor = self.n_times / min_n_times_required
            warn(
                f"n_times ({self.n_times}) is smaller than the minimum required ({min_n_times_required}). "
                "Adjusting parameters.", UserWarning
            )
            temp_filter_length_inp = max(1, int(temp_filter_length_inp * scaling_factor))
            pool_length_inp = max(1, int(pool_length_inp * scaling_factor))
            pool_stride_inp = max(1, int(pool_stride_inp * scaling_factor))
            temp_filter_length = max(1, int(temp_filter_length * scaling_factor))
            pool_length = max(1, int(pool_length * scaling_factor))
            pool_stride = max(1, int(pool_stride * scaling_factor))

        self.input_block = _FeatureExtractor(
            n_chans=self.n_chans,
            n_temporal_filters=n_temporal_filters,
            temporal_filter_length=temp_filter_length_inp,
            spatial_expansion=spatial_expansion,
            pool_length=pool_length_inp,
            pool_stride=pool_stride_inp,
            drop_prob=drop_prob_inp,
            activation=activation,
        )

        self.channel_expansion = nn.Sequential(
            nn.Conv2d(n_temporal_filters * spatial_expansion, ch_dim, (1, 1), bias=False),
            nn.BatchNorm2d(ch_dim),
            activation(),
        )

        seq_lengths = self._calculate_sequence_lengths(
            self.n_times,
            [temp_filter_length_inp, temp_filter_length],
            [pool_length_inp, pool_length],
            [pool_stride_inp, pool_stride],
        )

        self.channel_attention_block = _ChannelAttentionBlock(
            attention_mode=attention_mode,
            in_channels=ch_dim,
            temp_filter_length=temp_filter_length,
            pool_length=pool_length,
            pool_stride=pool_stride,
            drop_prob=drop_prob_attn,
            reduction_rate=reduction_rate,
            use_mlp=use_mlp,
            seq_len=seq_lengths[0],
            freq_idx=freq_idx,
            n_codewords=n_codewords,
            kernel_size=kernel_size,
            extra_params=extra_params,
            activation=activation,
        )

        self.flatten = nn.Flatten()
        self.classifier = nn.Linear(seq_lengths[-1] * ch_dim, self.n_outputs)
        
    def dim_checker(self, x):
        # 🌟【維度防禦】：如果輸入是 [Batch, 1, Channels, Time] 這種 4D 形狀
        # 強行把 index=1 的那個 1 擠掉，還原成原廠最愛的 3D: [Batch, Channels, Time]
        if x.ndim == 4 and x.shape[1] == 1:
            x = x.squeeze(1)

        # EEGMiner 的原生維度期望就是 [Batch, Channels, Time]，所以如果時間軸在中間，則進行 permute
        if x.shape[-1] == self.channels:
            x = x.permute(0, 2, 1)

        return x

    def forward(self, x):
        x = self.dim_checker(x)
        x = self.input_block(x)
        x = self.channel_expansion(x)
        x = self.channel_attention_block(x)
        features = self.flatten(x)
        
        if self.tsne:
            return features  # 攔截並回傳特徵
        return self.classifier(features) # 正常訓練回傳 Logits

    @staticmethod
    def _calculate_sequence_lengths(input_window_samples, kernel_lengths, pool_lengths, pool_strides):
        seq_lengths = []
        out = input_window_samples
        for k, pl, ps in zip(kernel_lengths, pool_lengths, pool_strides):
            out = math.floor(out + 2 * (k // 2) - k + 1)
            out = math.floor((out - pl) / ps + 1)
            out = max(1, out)
            seq_lengths.append(int(out))
        return seq_lengths

    @staticmethod
    def _get_min_n_times(pool_length_inp, pool_stride_inp, pool_length):
        return pool_stride_inp * (pool_length - 1) + pool_length_inp

class _FeatureExtractor(nn.Module):
    def __init__(self, n_chans, n_temporal_filters=40, temporal_filter_length=25, spatial_expansion=1, pool_length=75, pool_stride=15, drop_prob=0.5, activation=nn.ELU):
        super().__init__()
        self.ensure4d = Ensure4d()
        self.rearrange_input = Rearrange("b c t 1 -> b 1 c t")
        self.temporal_conv = nn.Conv2d(1, n_temporal_filters, kernel_size=(1, temporal_filter_length), padding=(0, temporal_filter_length // 2), bias=False)
        self.intermediate_bn = nn.BatchNorm2d(n_temporal_filters)
        self.spatial_conv = nn.Conv2d(n_temporal_filters, n_temporal_filters * spatial_expansion, kernel_size=(n_chans, 1), groups=n_temporal_filters, bias=False)
        self.bn = nn.BatchNorm2d(n_temporal_filters * spatial_expansion)
        self.nonlinearity = activation()
        self.pool = nn.AvgPool2d((1, pool_length), stride=(1, pool_stride))
        self.dropout = nn.Dropout(drop_prob)

    def forward(self, x):
        x = self.ensure4d(x)
        x = self.rearrange_input(x)
        x = self.temporal_conv(x)
        x = self.intermediate_bn(x)
        x = self.spatial_conv(x)
        x = self.bn(x)
        x = self.nonlinearity(x)
        x = self.pool(x)
        x = self.dropout(x)
        return x

class _ChannelAttentionBlock(nn.Module):
    def __init__(self, attention_mode=None, in_channels=16, temp_filter_length=15, pool_length=8, pool_stride=8, drop_prob=0.5, reduction_rate=4, use_mlp=False, seq_len=62, freq_idx=0, n_codewords=4, kernel_size=9, extra_params=False, activation=nn.ELU):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, (1, temp_filter_length), padding=(0, temp_filter_length // 2), bias=False, groups=in_channels),
            nn.Conv2d(in_channels, in_channels, (1, 1), bias=False),
            nn.BatchNorm2d(in_channels),
            activation(),
        )
        self.pool = nn.AvgPool2d((1, pool_length), stride=(1, pool_stride))
        self.dropout = nn.Dropout(drop_prob)
        self.attention_block = get_attention_block(attention_mode, in_channels, reduction_rate, use_mlp, seq_len, freq_idx, n_codewords, kernel_size, extra_params) if attention_mode is not None else None

    def forward(self, x):
        out = self.conv(x)
        if self.attention_block is not None:
            out = self.attention_block(out)
        out = self.pool(out)
        out = self.dropout(out)
        return out

def get_attention_block(attention_mode, ch_dim, reduction_rate, use_mlp, seq_len, freq_idx, n_codewords, kernel_size, extra_params):
    if attention_mode == "se": return SqueezeAndExcitation(in_channels=ch_dim, reduction_rate=reduction_rate)
    elif attention_mode == "gsop": return GSoP(in_channels=ch_dim, reduction_rate=reduction_rate)
    elif attention_mode == "fca": 
        assert seq_len is not None
        return FCA(in_channels=ch_dim, seq_len=seq_len, reduction_rate=reduction_rate, freq_idx=freq_idx)
    elif attention_mode == "encnet": return EncNet(in_channels=ch_dim, n_codewords=n_codewords)
    elif attention_mode == "eca": return ECA(in_channels=ch_dim, kernel_size=kernel_size)
    elif attention_mode == "ge":
        assert seq_len is not None
        return GatherExcite(in_channels=ch_dim, seq_len=seq_len, extra_params=extra_params, use_mlp=use_mlp, reduction_rate=reduction_rate)
    elif attention_mode == "gct": return GCT(in_channels=ch_dim)
    elif attention_mode == "srm": return SRM(in_channels=ch_dim, use_mlp=use_mlp, reduction_rate=reduction_rate)
    elif attention_mode == "cbam": return CBAM(in_channels=ch_dim, reduction_rate=reduction_rate, kernel_size=kernel_size)
    elif attention_mode == "cat": return CAT(in_channels=ch_dim, reduction_rate=reduction_rate, kernel_size=kernel_size)
    elif attention_mode == "catlite": return CATLite(ch_dim, reduction_rate=reduction_rate)
    else: raise NotImplementedError