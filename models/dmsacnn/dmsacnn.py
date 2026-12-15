#!/usr/bin/env python
# coding: utf-8
"""
All network architectures: FBCNet, EEGNet, DeepConvNet
@author: Ravikiran Mane
"""

import torch
import torch.nn as nn
from torchsummary import summary

import sys

current_module = sys.modules[__name__]

debug = False

class Conv2dWithConstraint(nn.Conv2d):
    def __init__(self, *args, doWeightNorm=True, max_norm=1, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super(Conv2dWithConstraint, self).__init__(*args, **kwargs)

    def forward(self, x):
        if self.doWeightNorm:
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super(Conv2dWithConstraint, self).forward(x)

class LinearWithConstraint(nn.Linear):
    def __init__(self, *args, doWeightNorm=True, max_norm=1, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super(LinearWithConstraint, self).__init__(*args, **kwargs)

    def forward(self, x):
        if self.doWeightNorm:
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super(LinearWithConstraint, self).forward(x)

class ActSquare(nn.Module):
    def __init__(self):
        super(ActSquare, self).__init__()
        pass

    def forward(self, x):
        return torch.square(x)


class ActLog(nn.Module):
    def __init__(self, eps=1e-06):
        super(ActLog, self).__init__()
        self.eps = eps

    def forward(self, x):
        return torch.log(torch.clamp(x, min=self.eps))

class lag_layer(nn.Module):


    def __init__(self, channel):
        super(lag_layer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: input features with shape [b, c, h, w]
        b, c, h, w = x.size()

        # feature descriptor on the global spatial information
        y = self.avg_pool(x)

        # Multi-scale information fusion
        y = self.sigmoid(y)

        return x * y.expand_as(x)

class DMS_Conv(nn.Module):
    def __init__(self, channels=20, timekernel=25):
        super(DMS_Conv, self).__init__()
        self.ts1 = nn.Sequential(
            Conv2dWithConstraint(1, channels , (1, timekernel), padding='same', max_norm=2)
        )
        self.ts2 = nn.Sequential(
            Conv2dWithConstraint(1, channels, (1, timekernel), padding='same', max_norm=2),
            Conv2dWithConstraint(channels, channels, (1, timekernel), padding='same', max_norm=2,
                                 groups=channels),
        )
        self.ts3 = nn.Sequential(
            Conv2dWithConstraint(1, channels, (1, timekernel), padding='same', max_norm=2),
            Conv2dWithConstraint(channels, channels, (1, timekernel), padding='same', max_norm=2,
                                 groups=channels),
            Conv2dWithConstraint(channels, channels, (1, timekernel), padding='same', max_norm=2,
                                 groups=channels),
        )

    def forward(self, x):
        x1 = self.ts1(x)
        x2 = self.ts2(x)
        x3 = self.ts3(x)
        x = torch.cat((x1, x2, x3), dim=1)
        return x

class HS_Conv(nn.Module):
    def __init__(self, channels=20, timekernel=25):
        super(HS_Conv, self).__init__()
        self.ts1 = nn.Sequential(
            Conv2dWithConstraint(1, channels , (1, timekernel), padding='same', max_norm=2)
        )
        self.ts2 = nn.Sequential(
            Conv2dWithConstraint(1, channels, (1, timekernel*2), padding='same', max_norm=2),
        )
        self.ts3 = nn.Sequential(
            Conv2dWithConstraint(1, channels, (1, timekernel*3), padding='same', max_norm=2),
        )

    def forward(self, x):
        x1 = self.ts1(x)
        x2 = self.ts2(x)
        x3 = self.ts3(x)
        x = torch.cat((x1, x2, x3), dim=1)
        return x

class SS_Conv(nn.Module):
    def __init__(self, channels=20, timekernel=25):
        super(SS_Conv, self).__init__()
        self.ts = nn.Sequential(
            Conv2dWithConstraint(1, channels , (1, timekernel), padding='same', max_norm=2)
        )


    def forward(self, x):
        x = self.ts(x)
        return x


class DMSACNN(nn.Module):
    def __init__(
        self, 
        channels: int = 22, 
        samples: int = 1000, 
        n_classes: int = 4,
        sfreq: float = 125,
        tsne: bool = False,
        dropout_p: float = 0.25
    ):
        super(DMSACNN, self).__init__()
        
        self.tsne = tsne
        self.timekernel = 25
        self.poolkernel = 85
        self.poolstride = 15
        self.n_filters = 20
        self.total_channels = self.n_filters * 3
        self.depth_multiplier = 2

        # 核心組件
        self.DMS_Conv = DMS_Conv(self.n_filters, self.timekernel)
        self.SP = nn.Sequential(
            Conv2dWithConstraint(
                self.total_channels, 
                self.total_channels * self.depth_multiplier, 
                (channels, 1), 
                max_norm=2, 
                groups=self.total_channels
            ),
            nn.InstanceNorm2d(self.total_channels * self.depth_multiplier, affine=True),
            ActSquare(),
            nn.AvgPool2d((1, self.poolkernel), (1, self.poolstride)),
            ActLog(),
        )
        self.LAG = nn.Sequential(
            lag_layer(self.total_channels * self.depth_multiplier),
            nn.Dropout(dropout_p)
        )

        # 動態計算 Flatten 後的維度
        dummy_x = torch.zeros(1, 1, channels, samples)
        with torch.no_grad():
            dummy_out = self._forward_features(dummy_x)
            flatten_dim = dummy_out.shape[1]

        self.FC = nn.Sequential(
            LinearWithConstraint(flatten_dim, n_classes, max_norm=0.5),
            nn.LogSoftmax(dim=1)
        )

    def _forward_features(self, x):
        x = self.DMS_Conv(x)
        x = self.SP(x)
        x = self.LAG(x)
        return torch.flatten(x, start_dim=1)

    def forward(self, x):
        # 確保 x 有通道維度 [Batch, 1, Channels, Samples]
        if x.ndim == 3:
            x = x.unsqueeze(1)
            
        y = self._forward_features(x)
        
        if self.tsne:
            return y
            
        x = self.FC(y)
        return x