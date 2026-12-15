import torch.nn as nn
import torch
import math
import torch.nn.functional as F


def pool_out(sample, kernel, stride=1, padding=0):
    return math.floor((sample + 2 * padding - kernel) / stride + 1)


def ceil_pool_out(sample, kernel, stride=1, padding=0):
    return math.ceil((sample + 2 * padding - kernel) / stride + 1)


def padding_same_tuple(kernel):
    kernel -= 1
    if kernel % 2 == 0:
        target = int(kernel / 2)
        return (target, target, 0, 0)
    target = int((kernel + 1) / 2)
    return (target, target - 1, 0, 0)


class EEGNet(nn.Module):
    def __init__(self, channels, samples, sfreq=125, n_classes=2, F1=8, F2=16, D=2, tsne=False):
        super(EEGNet, self).__init__()

        self.tp = samples
        self.ch = channels
        self.sf = sfreq
        self.n_class = n_classes
        self.half_sf = math.floor(self.sf / 2)
        self.quarter_half_sf = math.floor(self.half_sf / 4)

        self.F1 = F1
        self.F2 = F2
        self.D = D

        conv1_pads = padding_same_tuple(self.half_sf)
        self.conv1 = nn.Sequential(
            nn.ZeroPad2d(conv1_pads),
            nn.Conv2d(1, self.F1, (1, self.half_sf), bias=False),
            nn.BatchNorm2d(self.F1)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(self.F1, self.D * self.F1, (self.ch, 1), groups=self.F1, bias=False),
            nn.BatchNorm2d(self.D * self.F1),
            nn.ELU(),
            # nn.AvgPool2d((1, 4)),
            nn.AvgPool2d((1, 4), ceil_mode=True),
            nn.Dropout(0.5)  
        )

        conv3_pads = padding_same_tuple(self.quarter_half_sf)
        self.conv3 = nn.Sequential(
            nn.ZeroPad2d(conv3_pads),
            nn.Conv2d(
                self.D * self.F1,
                self.D * self.F1,
                (1, self.quarter_half_sf),
                groups=self.D * self.F1,
                bias=False,
            ),
            nn.Conv2d(self.D * self.F1, self.F2, (1, 1), bias=False),
            nn.BatchNorm2d(self.F2),
            nn.ELU(),
            # nn.AvgPool2d((1, 8)),
            nn.AvgPool2d((1, 8), ceil_mode=True),
            nn.Dropout(0.5)
        )

        fc_inSize = self._get_size(self.ch, self.tp)[1]
        self.classifier = nn.Linear(fc_inSize, self.n_class, bias=True)

        self.tsne = tsne

    def forward(self, x):
        if len(x.shape) != 4:
            x = x.unsqueeze(1)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)

        if self.tsne:
            features = x.view(x.size()[0], -1)
            return features

        x = x.view(x.size()[0], -1)
        x = self.classifier(x)
        return x

    def _get_size(self, ch, tsamp):
        out = tsamp
        out = ceil_pool_out(out, 4, 4)
        out = ceil_pool_out(out, 8, 8)
        return torch.Size([1, self.F2 * out])
