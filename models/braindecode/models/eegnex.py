import math
import torch
import torch.nn as nn
from einops.layers.torch import Rearrange

from models.braindecode.modules.convolution import Conv2dWithConstraint
from models.braindecode.modules.linear import LinearWithConstraint

class EEGNeX(nn.Module):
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
        filter_2: int = 32,
        drop_prob: float = 0.5,
        kernel_block_1_2: int = 64,
        kernel_block_4: int = 16,
        dilation_block_4: int = 2,
        avg_pool_block4: int = 4,
        kernel_block_5: int = 16,
        dilation_block_5: int = 4,
        avg_pool_block5: int = 8,
        max_norm_conv: float = 1.0,
        max_norm_linear: float = 0.25,
    ):
        super().__init__()
        self.channels = channels
        self.samples = samples
        self.n_classes = n_classes
        self.tsne = tsne
        
        # 參數設置
        self.filter_1 = filter_1
        self.filter_2 = filter_2
        self.filter_3 = self.filter_2 * depth_multiplier
        
        # 動態計算 Flatten 後的維度
        self.in_features = self._calculate_output_length(
            samples=samples, 
            avg_pool_block4=avg_pool_block4, 
            avg_pool_block5=avg_pool_block5, 
            filter_1=filter_1
        )

        # 1. 結構定義
        self.block_1 = nn.Sequential(
            Rearrange("batch ch time -> batch 1 ch time"),
            nn.Conv2d(1, filter_1, kernel_size=(1, kernel_block_1_2), padding="same", bias=False),
            nn.BatchNorm2d(filter_1),
        )

        self.block_2 = nn.Sequential(
            nn.Conv2d(filter_1, filter_2, kernel_size=(1, kernel_block_1_2), padding="same", bias=False),
            nn.BatchNorm2d(filter_2),
        )

        self.block_3 = nn.Sequential(
            Conv2dWithConstraint(filter_2, self.filter_3, max_norm=max_norm_conv, kernel_size=(channels, 1), groups=filter_2, bias=False),
            nn.BatchNorm2d(self.filter_3),
            activation(),
            nn.AvgPool2d(kernel_size=(1, avg_pool_block4), padding=(0, 1)),
            nn.Dropout(p=drop_prob),
        )

        self.block_4 = nn.Sequential(
            nn.Conv2d(self.filter_3, filter_2, kernel_size=(1, kernel_block_4), dilation=(1, dilation_block_4), padding="same", bias=False),
            nn.BatchNorm2d(filter_2),
        )

        self.block_5 = nn.Sequential(
            nn.Conv2d(filter_2, filter_1, kernel_size=(1, kernel_block_5), dilation=(1, dilation_block_5), padding="same", bias=False),
            nn.BatchNorm2d(filter_1),
            activation(),
            nn.AvgPool2d(kernel_size=(1, avg_pool_block5), padding=(0, 1)),
            nn.Dropout(p=drop_prob),
            nn.Flatten(),
        )

        self.final_layer = LinearWithConstraint(self.in_features, n_classes, max_norm=max_norm_linear)

    def dim_checker(self, x):
        # 確保 x 為 (B, C, T)
        if x.ndim == 4 and x.shape[1] == 1:
            x = x.squeeze(1)
        if x.shape[-1] == self.channels: 
            x = x.permute(0, 2, 1)
        return x

    def forward(self, x):
        x = self.dim_checker(x)
        x = self.block_1(x)
        x = self.block_2(x)
        x = self.block_3(x)
        x = self.block_4(x)
        features = self.block_5(x)
        
        if self.tsne:
            return features
        return self.final_layer(features)

    @staticmethod
    def _calculate_output_length(samples, avg_pool_block4, avg_pool_block5, filter_1) -> int:
        # 計算過程對應池化層設定
        T3 = math.floor((samples + 2 * 1 - avg_pool_block4) / avg_pool_block4) + 1
        T5 = math.floor((T3 + 2 * 1 - avg_pool_block5) / avg_pool_block5) + 1
        return filter_1 * T5