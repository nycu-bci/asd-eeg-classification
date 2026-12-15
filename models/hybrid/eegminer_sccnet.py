import torch
import torch.nn as nn

from models.base.sccnet import SCCNet
from models.braindecode.models.eegminer import EEGMiner


class EEGMinerSCCNet(nn.Module):
    def __init__(
        self,
        channels,
        samples,
        sfreq=125,
        n_classes=2,
        tsne=False,
        embedded_size=32,
        dropout=0.5,
    ):
        super().__init__()
        self.tsne = tsne

        self.eegminer_branch = EEGMiner(
            channels=channels,
            samples=samples,
            sfreq=sfreq,
            n_classes=n_classes,
            tsne=True,
        )
        self.sccnet_branch = SCCNet(
            C=channels,
            N=samples,
            sfreq=sfreq,
            n_classes=n_classes,
            tsne=True,
        )

        self.eegminer_projection = nn.Sequential(
            nn.Linear(self.eegminer_branch.n_features, embedded_size),
            nn.LayerNorm(embedded_size),
            nn.ELU(),
        )
        self.sccnet_projection = nn.Sequential(
            nn.Linear(self.sccnet_branch.fc_inSize, embedded_size),
            nn.LayerNorm(embedded_size),
            nn.ELU(),
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedded_size * 2, n_classes)

    def forward(self, x):
        eegminer_features = self.eegminer_branch(x)
        sccnet_features = self.sccnet_branch(x)

        eegminer_embedding = self.eegminer_projection(eegminer_features)
        sccnet_embedding = self.sccnet_projection(sccnet_features)

        fused_features = torch.cat([eegminer_embedding, sccnet_embedding], dim=1)
        fused_features = self.dropout(fused_features)

        if self.tsne:
            return fused_features
        return self.classifier(fused_features)
