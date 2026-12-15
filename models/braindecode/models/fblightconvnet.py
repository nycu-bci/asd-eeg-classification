import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Any
from einops.layers.torch import Rearrange
from mne.utils import warn

from models.braindecode.modules.filter import FilterBankLayer
from models.braindecode.modules.stats import LogVarLayer

class FBLightConvNet(nn.Module):
    def __init__(
        self,
        channels: int,
        samples: int,
        sfreq: float,
        n_classes: int = 2,
        tsne: bool = False,
        n_bands: int = 9,
        n_filters_spat: int = 32,
        n_dim: int = 3,
        stride_factor: int = 4,
        win_len: int = 250,
        heads: int = 8,
        weight_softmax: bool = True,
        bias: bool = False,
        activation: type[nn.Module] = nn.ELU,
        verbose: bool = False,
        filter_parameters: Optional[dict] = None,
    ):
        super().__init__()
        self.channels = channels
        self.samples = samples
        self.sfreq = sfreq
        self.n_classes = n_classes
        self.tsne = tsne
        
        self.n_bands = n_bands
        self.n_filters_spat = n_filters_spat

        # Checkers
        if self.samples <= 0:
            raise ValueError(f"samples must be positive, got {self.samples}.")
        if win_len <= 0:
            raise ValueError(f"win_len must be positive, got {win_len}.")

        self.win_len = min(int(win_len), int(self.samples))
        self.n_times_truncated = self.samples
        if self.samples % self.win_len != 0:
            warn(f"Samples ({self.samples}) not divisible by win_len ({self.win_len}). Truncating...", UserWarning)
            self.n_times_truncated = self.samples - (self.samples % self.win_len)
        if self.n_times_truncated <= 0:
            raise ValueError(
                f"n_times_truncated became {self.n_times_truncated}. "
                f"Check samples={self.samples}, win_len={self.win_len}."
            )

        # Spectral Filtering
        self.spectral_filtering = FilterBankLayer(
            n_chans=self.channels,
            sfreq=self.sfreq,
            band_filters=self.n_bands,
            verbose=verbose,
            **(filter_parameters or {})
        )
        self.n_bands = self.spectral_filtering.n_bands

        # Spatial Conv
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(self.n_bands, self.n_filters_spat, kernel_size=(self.channels, 1)),
            nn.BatchNorm2d(self.n_filters_spat),
            activation(),
        )

        self.temporal_layer = LogVarLayer(n_dim, False)
        self.flatten_layer = Rearrange("batch ... -> batch (...)")

        # LightWeightConv1D
        self.attn_conv = _LightweightConv1d(
            self.n_filters_spat,
            (self.n_times_truncated // self.win_len),
            heads=heads,
            weight_softmax=weight_softmax,
            bias=bias,
        )

        self.final_layer = nn.Linear(self.n_filters_spat, n_classes)

    def dim_checker(self, x):
        # 確保 x 為 (B, C, T)
        if x.ndim == 4 and x.shape[1] == 1:
            x = x.squeeze(1)
        if x.shape[-1] == self.channels: 
            x = x.permute(0, 2, 1)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dim_checker(x)
        batch_size = x.size(0)

        x = self.spectral_filtering(x)
        x = self.spatial_conv(x)
        
        # Truncate & Reshape
        x = x[:, :, :, :self.n_times_truncated]
        x = x.reshape([batch_size, self.n_filters_spat, -1, self.win_len])
        
        x = self.temporal_layer(x)
        features = self.attn_conv(x) # Shape: (batch, n_filters_spat, 1)
        features = self.flatten_layer(features) # Shape: (batch, n_filters_spat)

        if self.tsne:
            return features
        return self.final_layer(features)

class _LightweightConv1d(nn.Module):
    def __init__(self, input_size, kernel_size=1, padding=0, heads=1, weight_softmax=False, bias=False):
        super().__init__()
        self.heads = heads
        self.padding = padding
        self.weight_softmax = weight_softmax
        self.weight = nn.Parameter(torch.Tensor(heads, 1, kernel_size))
        self.bias = nn.Parameter(torch.Tensor(input_size)) if bias else None
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None: nn.init.constant_(self.bias, 0.0)

    def forward(self, input):
        B, C, T = input.size()
        weight = F.softmax(self.weight, dim=-1) if self.weight_softmax else self.weight
        input = input.view(-1, self.heads, T)
        output = F.conv1d(input, weight, padding=self.padding, groups=self.heads)
        output = output.view(B, C, -1)
        if self.bias is not None: output = output + self.bias.view(1, -1, 1)
        return output
