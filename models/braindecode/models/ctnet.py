import math
from typing import Optional, Union, List, Any

import torch
from einops.layers.torch import Rearrange
from mne.utils import warn
from torch import Tensor, nn

from models.braindecode.modules.blocks import FeedForwardBlock
from models.braindecode.modules.attention import MultiHeadAttention

class CTNet(nn.Module):
    def __init__(
        self,
        channels: int,          # 對應原 n_chans
        samples: int,           # 對應原 n_times
        n_classes: int = 2,     # 對應原 n_outputs
        sfreq: float = 125,
        tsne: bool = False,     # 新增 t-SNE 旗標
        activation_patch: type[nn.Module] = nn.ELU,
        activation_transformer: type[nn.Module] = nn.GELU,
        cnn_drop_prob: float = 0.3,
        att_positional_drop_prob: float = 0.1,
        final_drop_prob: float = 0.5,
        num_heads: int = 4,
        embed_dim: Optional[int] = 40,
        num_layers: int = 6,
        n_filters_time: Optional[int] = None,
        kernel_size: int = 64,
        depth_multiplier: Optional[int] = 2,
        pool_size_1: int = 8,
        pool_size_2: int = 8,
    ):
        super().__init__()
        self.n_chans = channels
        self.channels = channels
        self.n_times = samples
        self.n_outputs = n_classes
        self.sfreq = sfreq
        self.tsne = tsne

        self.activation_patch = activation_patch
        self.activation_transformer = activation_transformer
        self.cnn_drop_prob = cnn_drop_prob
        self.pool_size_1 = pool_size_1
        self.pool_size_2 = pool_size_2
        self.kernel_size = kernel_size
        self.att_positional_drop_prob = att_positional_drop_prob
        self.final_drop_prob = final_drop_prob
        self.num_heads = num_heads
        self.num_layers = num_layers
        
        self.sequence_length = math.floor(
            (math.floor((self.n_times - self.pool_size_1) / self.pool_size_1 + 1) - self.pool_size_2) / self.pool_size_2 + 1
        )

        self.depth_multiplier, self.n_filters_time, self.embed_dim = self._resolve_dims(
            depth_multiplier, n_filters_time, embed_dim
        )

        self.ensuredim = Rearrange("batch nchans time -> batch 1 nchans time")
        self.flatten = nn.Flatten()

        self.cnn = _PatchEmbeddingEEGNet(
            n_filters_time=self.n_filters_time,
            kernel_size=self.kernel_size,
            depth_multiplier=self.depth_multiplier,
            pool_size_1=self.pool_size_1,
            pool_size_2=self.pool_size_2,
            drop_prob=self.cnn_drop_prob,
            n_chans=self.n_chans,
            activation=self.activation_patch,
        )

        self.position = _PositionalEncoding(
            emb_size=self.embed_dim,
            drop_prob=self.att_positional_drop_prob,
            n_times=self.n_times,
            pool_size=self.pool_size_1,
        )

        self.trans = _TransformerEncoder(
            self.num_heads, self.num_layers, self.embed_dim, activation=self.activation_transformer
        )

        self.final_layer = nn.Linear(int(self.embed_dim * self.sequence_length), self.n_outputs)

    def dim_checker(self, x):
        # 🌟【維度防禦】：如果輸入是 [Batch, 1, Channels, Time] 這種 4D 形狀
        # 強行把 index=1 的那個 1 擠掉，還原成原廠最愛的 3D: [Batch, Channels, Time]
        if x.ndim == 4 and x.shape[1] == 1:
            x = x.squeeze(1)

        # EEGMiner 的原生維度期望就是 [Batch, Channels, Time]，所以如果時間軸在中間，則進行 permute
        if x.shape[-1] == self.channels:
            x = x.permute(0, 2, 1)

        return x

    def forward(self, x: Tensor) -> Tensor:
        x = self.dim_checker(x)
        x = self.ensuredim(x)
        cnn = self.cnn(x)
        cnn = cnn * math.sqrt(self.embed_dim)
        cnn = self.position(cnn)
        trans = self.trans(cnn)
        features = self.flatten(cnn + trans)
        
        if self.tsne:
            return features
        return self.final_layer(features)

    @staticmethod
    def _resolve_dims(depth_multiplier, n_filters_time, emb_size):
        # 此處邏輯保持不變，用於自動推導維度
        if emb_size is None:
            emb_size = depth_multiplier * n_filters_time
        elif n_filters_time is None:
            n_filters_time = emb_size // depth_multiplier
        elif depth_multiplier is None:
            depth_multiplier = emb_size // n_filters_time
        return depth_multiplier, n_filters_time, emb_size

class _PatchEmbeddingEEGNet(nn.Module):
    def __init__(
        self,
        n_filters_time: int = 16,
        kernel_size: int = 64,
        depth_multiplier: int = 2,
        pool_size_1: int = 8,
        pool_size_2: int = 8,
        drop_prob: float = 0.3,
        n_chans: int = 22,
        activation: type[nn.Module] = nn.ELU,
    ):
        super().__init__()
        n_filters_out = depth_multiplier * n_filters_time
        self.eegnet_module = nn.Sequential(
            # Temporal convolution
            nn.Conv2d(
                in_channels=1,
                out_channels=n_filters_time,
                kernel_size=(1, kernel_size),
                stride=(1, 1),
                padding="same",
                bias=False,
            ),
            nn.BatchNorm2d(n_filters_time),
            # Channel depth-wise convolution
            nn.Conv2d(
                in_channels=n_filters_time,
                out_channels=n_filters_out,
                kernel_size=(n_chans, 1),
                stride=(1, 1),
                groups=n_filters_time,
                padding="valid",
                bias=False,
            ),
            nn.BatchNorm2d(n_filters_out),
            activation(),
            # First average pooling
            nn.AvgPool2d(kernel_size=(1, pool_size_1)),
            nn.Dropout(drop_prob),
            # Spatial convolution
            nn.Conv2d(
                in_channels=n_filters_out,
                out_channels=n_filters_out,
                kernel_size=(1, 16),
                padding="same",
                bias=False,
            ),
            nn.BatchNorm2d(n_filters_out),
            activation(),
            # Second average pooling
            nn.AvgPool2d(kernel_size=(1, pool_size_2)),
            nn.Dropout(drop_prob),
        )

        self.projection = nn.Sequential(
            Rearrange("b e h w -> b (h w) e"),
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass of the Patch Embedding CNN.

        Parameters
        ----------
        x : Tensor
            Input tensor of shape (batch_size, 1, n_channels, n_times).

        Returns
        -------
        Tensor
            Embedded patches of shape (batch_size, num_patches, embedding_dim).
        """
        x = self.eegnet_module(x)
        x = self.projection(x)
        return x


class _ResidualAdd(nn.Module):
    def __init__(self, module: nn.Module, emb_size: int, drop_p: float):
        super().__init__()
        self.module = module
        self.drop = nn.Dropout(drop_p)
        self.layernorm = nn.LayerNorm(emb_size)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass with residual connection.

        Parameters
        ----------
        x : Tensor
            Input tensor.
        **kwargs : Any
            Additional arguments.

        Returns
        -------
        Tensor
            Output tensor after applying residual connection.
        """
        res = self.module(x)
        out = self.layernorm(self.drop(res) + x)
        return out


class _TransformerEncoderBlock(nn.Module):
    def __init__(
        self,
        dim_feedforward: int,
        num_heads: int = 4,
        drop_prob: float = 0.5,
        forward_expansion: int = 4,
        forward_drop_p: float = 0.5,
        activation: type[nn.Module] = nn.GELU,
    ):
        super().__init__()
        self.attention = _ResidualAdd(
            nn.Sequential(
                MultiHeadAttention(dim_feedforward, num_heads, drop_prob),
            ),
            dim_feedforward,
            drop_prob,
        )
        self.feed_forward = _ResidualAdd(
            nn.Sequential(
                FeedForwardBlock(
                    dim_feedforward,
                    expansion=forward_expansion,
                    drop_p=forward_drop_p,
                    activation=activation,
                ),
            ),
            dim_feedforward,
            drop_prob,
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass of the transformer encoder block.

        Parameters
        ----------
        x : Tensor
            Input tensor.
        **kwargs : Any
            Additional arguments.

        Returns
        -------
        Tensor
            Output tensor after transformer encoder block.
        """
        x = self.attention(x)
        x = self.feed_forward(x)
        return x


class _TransformerEncoder(nn.Module):
    def __init__(
        self,
        nheads: int,
        depth: int,
        dim_feedforward: int,
        activation: type[nn.Module] = nn.GELU,
    ):
        super().__init__()
        self.layers = nn.Sequential(
            *[
                _TransformerEncoderBlock(
                    dim_feedforward=dim_feedforward,
                    num_heads=nheads,
                    activation=activation,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass of the transformer encoder.

        Parameters
        ----------
        x : Tensor
            Input tensor.

        Returns
        -------
        Tensor
            Output tensor after transformer encoder.
        """
        return self.layers(x)


class _PositionalEncoding(nn.Module):
    def __init__(
        self,
        n_times: int,
        emb_size: int,
        length: int = 100,
        drop_prob: float = 0.1,
        pool_size: int = 8,
    ):
        super().__init__()
        self.pool_size = pool_size
        self.n_times = n_times

        if int(n_times / (pool_size * pool_size)) > length:
            warn(
                "the temporal dimensional is too long for this default length. "
                "The length parameter will be automatically adjusted to "
                "avoid inference issues."
            )
            length = int(n_times / (pool_size * pool_size))

        self.dropout = nn.Dropout(drop_prob)
        self.encoding = nn.Parameter(torch.randn(1, length, emb_size))

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass of the positional encoding.

        Parameters
        ----------
        x : Tensor
            Input tensor of shape (batch_size, sequence_length, embedding_dim).

        Returns
        -------
        Tensor
            Tensor with positional encoding added.
        """
        seq_length = x.size(1)
        encoding = self.encoding[:, :seq_length, :]
        x = x + encoding
        return self.dropout(x)