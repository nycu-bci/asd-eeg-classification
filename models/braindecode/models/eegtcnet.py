import torch
import torch.nn as nn
from einops.layers.torch import Rearrange

from models.braindecode.modules.convolution import Conv2dWithConstraint
from models.braindecode.modules.linear import MaxNormLinear
from models.braindecode.modules.layers import Chomp1d

class EEGTCNet(nn.Module):
    def __init__(
        self,
        channels: int,
        samples: int,
        n_classes: int = 2,
        sfreq: float = 125,
        tsne: bool = False,
        activation: type[nn.Module] = nn.ELU,
        depth_multiplier: int = 2,
        filter_1: int = 8,
        kern_length: int = 64,
        drop_prob: float = 0.5,
        depth: int = 2,
        kernel_size: int = 4,
        filters: int = 12,
        max_norm_const: float = 0.25,
    ):
        super().__init__()
        self.channels = channels
        self.samples = samples
        self.n_classes = n_classes
        self.tsne = tsne
        
        self.filter_1 = filter_1
        self.filter_2 = filter_1 * depth_multiplier

        self.arrange_dim_input = Rearrange("batch channels samples -> batch 1 samples channels")
        
        # EEGNet_TC Block
        self.eegnet_tc = _EEGNetTC(
            n_chans=channels,
            filter_1=filter_1,
            kern_length=kern_length,
            depth_multiplier=depth_multiplier,
            drop_prob=drop_prob,
            activation=activation,
        )
        self.arrange_dim_eegnet = Rearrange("batch filter2 rtimes 1 -> batch rtimes filter2")

        # TCN Block
        self.tcn_block = _TCNBlock(
            input_dimension=self.filter_2,
            depth=depth,
            kernel_size=kernel_size,
            filters=filters,
            drop_prob=drop_prob,
            activation=activation,
        )

        # Classification Block
        self.final_layer = MaxNormLinear(
            in_features=filters,
            out_features=n_classes,
            max_norm_val=max_norm_const,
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
        x = self.arrange_dim_input(x)  # (batch_size, 1, samples, channels)
        x = self.eegnet_tc(x)          # (batch_size, filter2, reduced_time, 1)

        x = self.arrange_dim_eegnet(x) # (batch_size, reduced_time, filter2)
        x = self.tcn_block(x)          # (batch_size, time_steps, filters)

        # 取最後一個時間步特徵
        features = x[:, -1, :]         # (batch_size, filters)

        if self.tsne:
            return features
        return self.final_layer(features)

# --- 以下類別保持原樣以維護功能 ---

class _EEGNetTC(nn.Module):
    def __init__(self, n_chans, filter_1, kern_length, depth_multiplier, drop_prob, activation):
        super().__init__()
        self.activation = activation()
        self.filter_1 = filter_1
        self.filter_2 = filter_1 * depth_multiplier
        
        self.conv1 = nn.Conv2d(1, self.filter_1, kernel_size=(kern_length, 1), padding=(kern_length // 2, 0), bias=False)
        self.bn1 = nn.BatchNorm2d(self.filter_1)
        self.depthwise_conv = nn.Conv2d(self.filter_1, self.filter_2, kernel_size=(1, n_chans), groups=self.filter_1, bias=False)
        self.bn2 = nn.BatchNorm2d(self.filter_2)
        self.pool1 = nn.AvgPool2d(kernel_size=(8, 1))
        self.drop1 = nn.Dropout(p=drop_prob)
        self.separable_conv_depthwise = nn.Conv2d(self.filter_2, self.filter_2, kernel_size=(self.filter_2, 1), groups=self.filter_2, padding=(self.filter_2 // 2, 0), bias=False)
        self.separable_conv_pointwise = nn.Conv2d(self.filter_2, self.filter_2, kernel_size=(1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(self.filter_2)
        self.pool2 = nn.AvgPool2d(kernel_size=(self.filter_1, 1))
        self.drop2 = nn.Dropout(p=drop_prob)

    def forward(self, x):
        x = self.activation(self.bn1(self.conv1(x)))
        x = self.drop1(self.pool1(self.activation(self.bn2(self.depthwise_conv(x)))))
        x = self.drop2(self.pool2(self.bn3(self.separable_conv_pointwise(self.separable_conv_depthwise(x)))))
        return self.activation(x)

class _TCNBlock(nn.Module):
    def __init__(self, input_dimension, depth, kernel_size, filters, drop_prob, activation):
        super().__init__()
        self.activation = activation()
        self.layers = nn.ModuleList()
        self.downsample = nn.Conv1d(input_dimension, filters, kernel_size=1, bias=False) if input_dimension != filters else None
        for i in range(depth):
            dilation = 2**i
            padding = (kernel_size - 1) * dilation
            conv_block = nn.Sequential(
                nn.Conv1d(input_dimension if i == 0 else filters, filters, kernel_size=kernel_size, dilation=dilation, padding=padding, bias=False),
                Chomp1d(padding), self.activation, nn.Dropout(drop_prob),
                nn.Conv1d(filters, filters, kernel_size=kernel_size, dilation=dilation, padding=padding, bias=False),
                Chomp1d(padding), self.activation, nn.Dropout(drop_prob)
            )
            self.layers.append(conv_block)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        res = x if self.downsample is None else self.downsample(x)
        for layer in self.layers:
            out = layer(x) + res
            res = self.activation(out)
            x = res
        return x.permute(0, 2, 1)