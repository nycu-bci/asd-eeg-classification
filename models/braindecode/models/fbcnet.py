import torch
import torch.nn as nn
from typing import Any, Optional
from einops.layers.torch import Rearrange

from models.braindecode.modules.convolution import Conv2dWithConstraint
from models.braindecode.modules.filter import FilterBankLayer
from models.braindecode.modules.linear import LinearWithConstraint
from models.braindecode.modules.stats import (
    LogVarLayer,
    MaxLayer,
    MeanLayer,
    StdLayer,
    VarLayer,
)
from mne.utils import warn

_valid_layers = {
    "VarLayer": VarLayer,
    "StdLayer": StdLayer,
    "LogVarLayer": LogVarLayer,
    "MeanLayer": MeanLayer,
    "MaxLayer": MaxLayer,
}

class FBCNet(nn.Module):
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
        temporal_layer: str = "LogVarLayer",
        stride_factor: int = 4,
        activation: type[nn.Module] = nn.SiLU,
        linear_max_norm: float = 0.5,
        cnn_max_norm: float = 2.0,
        filter_parameters: Optional[dict[Any, Any]] = None,
    ):
        super().__init__()
        self.channels = channels
        self.samples = samples
        self.sfreq = sfreq
        self.n_classes = n_classes
        self.tsne = tsne
        self.n_bands = n_bands
        self.n_filters_spat = n_filters_spat
        self.n_dim = n_dim
        self.stride_factor = stride_factor
        self.filter_parameters = filter_parameters or {}

        if temporal_layer not in _valid_layers:
            raise NotImplementedError(f"Temporal layer '{temporal_layer}' not implemented.")

        if self.samples % self.stride_factor != 0:
            warn(f"Samples ({self.samples}) not divisible by stride_factor ({self.stride_factor}).", UserWarning)

        # 1. Spectral Filtering
        self.spectral_filtering = FilterBankLayer(
            n_chans=self.channels,
            sfreq=self.sfreq,
            band_filters=self.n_bands,
            verbose=False,
            **self.filter_parameters,
        )
        self.n_bands = self.spectral_filtering.n_bands

        # 2. Spatial Convolution Block (SCB)
        self.spatial_conv = nn.Sequential(
            Conv2dWithConstraint(
                in_channels=self.n_bands,
                out_channels=self.n_filters_spat * self.n_bands,
                kernel_size=(self.channels, 1),
                groups=self.n_bands,
                max_norm=cnn_max_norm,
                padding=0,
            ),
            nn.BatchNorm2d(self.n_filters_spat * self.n_bands),
            activation(),
        )

        # 3. Padding logic
        self.padding_size = stride_factor - (self.samples % stride_factor) if self.samples % stride_factor != 0 else 0
        self.padding_layer = nn.ConstantPad1d((0, self.padding_size), 0.0) if self.padding_size > 0 else nn.Identity()
        self.n_times_padded = self.samples + self.padding_size

        # 4. Aggregator & Flatten
        self.temporal_layer = _valid_layers[temporal_layer](dim=self.n_dim)
        self.flatten_layer = Rearrange("batch ... -> batch (...)")

        # 5. Final Layer
        self.final_layer = LinearWithConstraint(
            in_features=self.n_filters_spat * self.n_bands * self.stride_factor,
            out_features=self.n_classes,
            max_norm=linear_max_norm,
        )

    def dim_checker(self, x):
        # 確保 x 為 (B, C, T)
        if x.ndim == 4 and x.shape[1] == 1:
            x = x.squeeze(1)
        if x.shape[-1] == self.channels: 
            x = x.permute(0, 2, 1)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dim_checker(x)
        
        # Spectral Filtering
        x = self.spectral_filtering(x)
        
        # Spatial Conv
        x = self.spatial_conv(x)
        batch_size, channels, _, _ = x.shape
        
        # Padding
        x = self.padding_layer(x)
        
        # Reshape for Temporal Aggregator
        x = x.view(batch_size, channels, self.stride_factor, self.n_times_padded // self.stride_factor)
        
        # Aggregation
        x = self.temporal_layer(x)
        
        # Flatten
        features = self.flatten_layer(x)
        
        if self.tsne:
            return features
        return self.final_layer(features)