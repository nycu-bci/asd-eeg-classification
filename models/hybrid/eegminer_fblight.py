import torch
import torch.nn as nn

from models.braindecode.models.eegminer import EEGMiner
from models.braindecode.models.fblightconvnet import FBLightConvNet


class EEGMinerFBLight(nn.Module):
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
        self.fblight_branch = FBLightConvNet(
            channels=channels,
            samples=samples,
            sfreq=sfreq,
            n_classes=n_classes,
            tsne=True,
        )

        self.eegminer_projection = nn.Sequential(
            nn.Linear(self.eegminer_branch.n_features, embedded_size),
            nn.LayerNorm(embedded_size),
            nn.ELU(),
        )
        self.fblight_projection = nn.Sequential(
            nn.Linear(self.fblight_branch.n_filters_spat, embedded_size),
            nn.LayerNorm(embedded_size),
            nn.ELU(),
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedded_size * 2, n_classes)

    def forward(self, x):
        eegminer_features = self.eegminer_branch(x)
        fblight_features = self.fblight_branch(x)

        eegminer_embedding = self.eegminer_projection(eegminer_features)
        fblight_embedding = self.fblight_projection(fblight_features)

        fused_features = torch.cat([eegminer_embedding, fblight_embedding], dim=1)
        fused_features = self.dropout(fused_features)

        if self.tsne:
            return fused_features
        return self.classifier(fused_features)
