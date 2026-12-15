import math
import torch
from einops.layers.torch import Rearrange
from torch import nn

from models.braindecode.modules.convolution import DepthwiseConv2d
from models.braindecode.modules.blocks import InceptionBlock
from models.braindecode.modules.layers import Ensure4d

class LambdaLayer(nn.Module):
    def __init__(self, func):
        super().__init__()
        self.func = func
    def forward(self, x):
        return self.func(x)

class EEGITNet(nn.Sequential):
    def __init__(
        self,
        channels: int, 
        samples: int,
        n_classes: int = 2,
        sfreq: float = 125,
        tsne: bool = False,
        n_filters_time: int = 2,
        kernel_length: int = 16,
        pool_kernel: int = 4,
        tcn_in_channel: int = 14,
        tcn_kernel_size: int = 4,
        tcn_padding: int = 3,
        drop_prob: float = 0.4,
        tcn_dilatation: int = 1,
        activation: type[nn.Module] = nn.ELU,
    ):
        super().__init__()
        self.channels = channels
        self.n_times = samples
        self.n_outputs = n_classes
        self.tsne = tsne

        # 1. 將 dim_checker 封裝為模組加入 Sequential
        self.add_module("dim_checker_layer", LambdaLayer(self.dim_checker))

        # 2. 原有的輸入處理
        self.add_module(
            "input_preprocess",
            nn.Sequential(Ensure4d(), Rearrange("ba ch t 1 -> ba 1 ch t")),
        )

        # 3. 原有的 inception 結構
        block11 = self._get_inception_branch(channels, n_filters_time, kernel_length, activation)
        block12 = self._get_inception_branch(channels, n_filters_time * 2, kernel_length * 2, activation)
        block13 = self._get_inception_branch(channels, n_filters_time * 4, kernel_length * 4, activation)
        self.add_module("inception_block", InceptionBlock((block11, block12, block13)))
        
        self.add_module("pooling", nn.Sequential(nn.AvgPool2d(kernel_size=(1, pool_kernel)), nn.Dropout(drop_prob)))

        # 4. TC Blocks
        for i in range(4):
            dil = tcn_dilatation * (2**i)
            pad = tcn_padding * (2**i)
            self.add_module(f"TC_block{i+1}", _TCBlock(tcn_in_channel, tcn_kernel_size, dil, pad, drop_prob, activation))

        # 5. Reduction & Classifier
        self.add_module("dim_reduction", nn.Sequential(
            nn.Conv2d(tcn_in_channel, tcn_in_channel * 2, kernel_size=(1, 1)),
            nn.BatchNorm2d(tcn_in_channel * 2),
            activation(),
            nn.AvgPool2d((1, tcn_kernel_size)),
            nn.Dropout(drop_prob),
        ))
        
        self.add_module("flatten", nn.Flatten())
        
        # 🌟 自動校準機制：利用 dummy input 算出正確的 num_features
        with torch.no_grad():
            # 建立一個測試用的 dummy input: (batch=1, channels, samples)
            dummy = torch.zeros(1, self.channels, self.n_times)
            
            # 依序跑過前面的所有模組 (除了 final_layer)
            # 注意：這裡我們暫時不把 final_layer 加入 self，或是用個暫時的變數
            x = dummy
            for name, module in self.named_children():
                if name == "final_layer": continue
                x = module(x)
            
            num_features = x.shape[1]
            print(f"DEBUG: Calculated num_features = {num_features}")

        # 使用計算出的正確值初始化 Linear 層
        self.add_module("final_layer", nn.Linear(num_features, self.n_outputs))

    def dim_checker(self, x):
        if x.ndim == 4 and x.shape[1] == 1: x = x.squeeze(1)
        if x.shape[-1] == self.channels: x = x.permute(0, 2, 1)
        return x

    def forward(self, x):
        # 因為繼承自 nn.Sequential，這裡會依序執行所有 module
        # 但為了實作 tsne 的攔截，我們需要特殊處理
        for name, module in self.named_children():
            if name == "final_layer" and self.tsne:
                return x # 在分類層前攔截
            x = module(x)
        return x

    @staticmethod
    def _get_inception_branch(in_channels, out_channels, kernel_length, activation):
        return nn.Sequential(
            nn.Conv2d(1, out_channels, kernel_size=(1, kernel_length), padding="same", bias=False),
            nn.BatchNorm2d(out_channels),
            DepthwiseConv2d(out_channels, kernel_size=(in_channels, 1), depth_multiplier=1, bias=False, padding="valid"),
            nn.BatchNorm2d(out_channels),
            activation(),
        )

class _TCBlock(nn.Module):
    def __init__(self, in_ch, kernel_length, dilatation, padding, drop_prob=0.4, activation=nn.ELU):
        super().__init__()
        self.pad = padding
        self.tc1 = nn.Sequential(
            DepthwiseConv2d(in_ch, kernel_size=(1, kernel_length), depth_multiplier=1, dilation=(1, dilatation), bias=False, padding="valid"),
            nn.BatchNorm2d(in_ch),
            activation(),
            nn.Dropout(drop_prob),
        )
        self.tc2 = nn.Sequential(
            DepthwiseConv2d(in_ch, kernel_size=(1, kernel_length), depth_multiplier=1, dilation=(1, dilatation), bias=False, padding="valid"),
            nn.BatchNorm2d(in_ch),
            activation(),
            nn.Dropout(drop_prob),
        )

    def forward(self, x):
        residual = x
        paddings = (self.pad, 0, 0, 0, 0, 0, 0, 0)
        x = nn.functional.pad(x, paddings)
        x = self.tc1(x)
        x = nn.functional.pad(x, paddings)
        return self.tc2(x) + residual