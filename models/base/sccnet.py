import torch.nn as nn
import torch
import math
import torch.nn.functional as F

class SCCNet(nn.Module):
    def __init__(self, C, N, sfreq=125.0, n_classes=2, Nu=None, Nt=1, Nc=20, dropoutRate=0.5, tsne=False):
        super(SCCNet, self).__init__()
        Nu = C if Nu is None else Nu

        self.fs1 = int(math.floor(sfreq * 0.1))

        self.conv1 = nn.Conv2d(1, Nu, (C, Nt))
        self.Bn1 = nn.BatchNorm2d(Nu)
        self.conv2 = nn.Conv2d(Nu, Nc, (1, int(self.fs1)), padding=(0, int(self.fs1 / 2)))
        self.Bn2 = nn.BatchNorm2d(Nc)

        self.Drop1 = nn.Dropout(dropoutRate)
        self.AvgPool1 = nn.AvgPool2d((1, int(sfreq / 2)), stride=(1, int(self.fs1)))
        self.fc_inSize = self.get_size(C, N)[1]
        self.classifier = nn.Linear(self.fc_inSize, n_classes, bias=True)

        self.tsne = tsne

    def forward(self, x):
        x = self.conv1(x)
        x = self.Bn1(x)

        x = self.conv2(x)
        x = self.Bn2(x)

        x = x ** 2
        x = self.Drop1(x)
        x = self.AvgPool1(x)

        x = torch.log(x)
        
        if self.tsne:
            features = x.view(x.size()[0], -1)
            return features
        
        x = x.view(-1, self.fc_inSize)
        x = self.classifier(x)

        return x

    def get_size(self, C, N):
        data = torch.ones((1, 1, C, N))
        x = self.conv1(data)
        x = self.Bn1(x)
        x = self.conv2(x)
        x = self.Bn2(x)
        x = self.AvgPool1(x)
        x = x.view(x.size()[0], -1)
        return x.size()