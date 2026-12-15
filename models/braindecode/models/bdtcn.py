# Authors: Patryk Chrabaszcz
#          Lukas Gemein <l.gemein@gmail.com>
#          Poshiang (Custom pure PyTorch patch with original parameter names)
#
# License: BSD-3
import math
import torch
from torch import nn
from torch.nn import init

# =========================================================================
# 🛡️ 1. 新舊 PyTorch 環境相容防線 (解決 weight_norm 在 Python 3.9 / 舊 PyTorch 的相容 Bug)
# =========================================================================
try:
    # 新版 PyTorch (2.1+) 的路徑
    from torch.nn.utils.parametrizations import weight_norm
except ImportError:
    # 舊版 PyTorch (1.x ~ 2.0) 的路徑
    from torch.nn.utils import weight_norm


# =========================================================================
# 🛠️ 2. 手工自建原廠組件 (徹底拔除對 braindecode.modules 的 import 依賴)
# =========================================================================
class Ensure4d(nn.Module):
    """將 3D Tensor [B, C, T] 轉換為 4D Tensor [B, C, T, 1]"""
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            return x.unsqueeze(-1)
        return x


class Chomp1d(nn.Module):
    """因應因果卷積 (Causal Convolution) 所產生的 Padding 進行尾端裁剪"""
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class SqueezeFinalOutput(nn.Module):
    """移除最後一個維度，確保與後續維度相容"""
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] == 1:
            return x.squeeze(-1)
        return x


# =========================================================================
# 👑 3. 完全體獨立 BDTCN 模型核心
# =========================================================================
class BDTCN(nn.Module):  # 🌟 100% 純淨無外部污染的標準 nn.Module
    r"""Pure PyTorch implementation of Braindecode TCN.
    Fully independent from braindecode package with dynamic dimension alignment.
    """

    def __init__(
        self,
        channels,          # 通道數
        samples,           # 時間點數
        n_classes=2,       # 類別數
        sfreq=125,         # 採樣頻率 (保留以相容原本的呼叫介面)
        tsne=False,        # t-SNE 旗標
        n_blocks=3,
        n_filters=30,
        kernel_size=5,
        drop_prob=0.5,
        activation: type[nn.Module] = nn.ReLU,
    ):
        super().__init__()

        self.n_chans = channels
        self.n_outputs = n_classes
        self.n_times = samples
        self.tsne = tsne
        self.channels = channels  # 提供給 dim_checker 辨識

        # 核心 TCN 網絡
        self.base_tcn = TCN(
            n_chans=self.n_chans,
            n_outputs=self.n_outputs,
            n_blocks=n_blocks,
            n_filters=n_filters,
            kernel_size=kernel_size,
            drop_prob=drop_prob,
            activation=activation,
        )

        # BDTCN 本體的時間軸全域池化與拉平層
        self.final_layer = torch.nn.Sequential(
            torch.nn.AdaptiveAvgPool1d(1), torch.nn.Flatten()
        )

    def dim_checker(self, x):
        # 🌟【維度防禦】：如果輸入是 [Batch, 1, Channels, Time] 這種 4D 形狀
        # 強行把 index=1 的那個 1 擠掉，還原成原廠最愛的 3D: [Batch, Channels, Time]
        if x.ndim == 4 and x.shape[1] == 1:
            x = x.squeeze(1)

        # 確保最後形狀一定是 [Batch, Channels, Time]
        if x.shape[-1] == self.channels:
            x = x.permute(0, 2, 1)

        return x

    def forward(self, x):
        # 1. 通過維度防禦線
        x = self.dim_checker(x)

        if self.tsne:
            # 🎨【t-SNE 模式】：完全本地執行的拉平黑魔法
            x = self.base_tcn.ensuredims(x)
            x = x.squeeze(3)
            x = self.base_tcn.temporal_blocks(x)

            # 轉置為 [Batch, Time, Channels]
            feature = x.transpose(1, 2).contiguous()

            # 暴力將 Time * Channels 全面拉平成適合 t-SNE 的二維特徵矩陣
            final_features = torch.flatten(feature, start_dim=1)
            return final_features
        else:
            # 🎯【正常訓練模式】：最純粹的 PyTorch 資料流
            x = self.base_tcn(x)
            logits = self.final_layer(x)
            return logits


class TCN(nn.Module):
    def __init__(
        self,
        n_chans=None,
        n_outputs=None,
        n_blocks=3,
        n_filters=30,
        kernel_size=5,
        drop_prob=0.5,
        activation: type[nn.Module] = nn.ReLU,
    ):
        super().__init__()
        self.mapping = {
            "fc.weight": "final_layer.fc.weight",
            "fc.bias": "final_layer.fc.bias",
        }
        self.ensuredims = Ensure4d()  # 呼叫手動建立的本地組件
        t_blocks = nn.Sequential()
        for i in range(n_blocks):
            n_inputs = n_chans if i == 0 else n_filters
            dilation_size = 2**i
            t_blocks.add_module(
                "temporal_block_{:d}".format(i),
                _TemporalBlock(
                    n_inputs=n_inputs,
                    n_outputs=n_filters,
                    kernel_size=kernel_size,
                    stride=1,
                    dilation=dilation_size,
                    padding=(kernel_size - 1) * dilation_size,
                    drop_prob=drop_prob,
                    activation=activation,
                ),
            )
        self.temporal_blocks = t_blocks

        self.final_layer = _FinalLayer(
            in_features=n_filters,
            out_features=n_outputs,
        )
        self.min_len = 1
        for i in range(n_blocks):
            dilation = 2**i
            self.min_len += 2 * (kernel_size - 1) * dilation

        self.train()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ensuredims(x)
        (batch_size, _, time_size, _) = x.size()
        assert time_size >= self.min_len
        x = x.squeeze(3)
        x = self.temporal_blocks(x)
        x = x.transpose(1, 2).contiguous()
        out = self.final_layer(x, batch_size, time_size, self.min_len)
        return out


class _FinalLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features=in_features, out_features=out_features)
        self.out_fun = nn.Identity()
        self.squeeze = SqueezeFinalOutput()  # 呼叫手動建立的本地組件

    def forward(
        self, x: torch.Tensor, batch_size: int, time_size: int, min_len: int
    ) -> torch.Tensor:
        fc_out = self.fc(x.view(batch_size * time_size, x.size(2)))
        fc_out = self.out_fun(fc_out)
        fc_out = fc_out.view(batch_size, time_size, fc_out.size(1))
        out_size = 1 + max(0, time_size - min_len)
        out = fc_out[:, -out_size:, :].transpose(1, 2)
        return self.squeeze(out[:, :, :, None])


class _TemporalBlock(nn.Module):
    def __init__(
        self,
        n_inputs,
        n_outputs,
        kernel_size,
        stride,
        dilation,
        padding,
        drop_prob,
        activation: type[nn.Module] = nn.ReLU,
    ):
        super().__init__()
        self.conv1 = weight_norm(
            nn.Conv1d(
                n_inputs,
                n_outputs,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
            )
        )
        self.chomp1 = Chomp1d(padding)  # 呼叫手動建立的本地組件
        self.relu1 = activation()
        self.dropout1 = nn.Dropout2d(drop_prob)

        self.conv2 = weight_norm(
            nn.Conv1d(
                n_outputs,
                n_outputs,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
            )
        )
        self.chomp2 = Chomp1d(padding)  # 呼叫手動建立的本地組件
        self.relu2 = activation()
        self.dropout2 = nn.Dropout2d(drop_prob)

        self.downsample = (
            nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        )
        self.relu = activation()

        init.normal_(self.conv1.weight, 0, 0.01)
        init.normal_(self.conv2.weight, 0, 0.01)
        if self.downsample is not None:
            init.normal_(self.downsample.weight, 0, 0.01)

    def forward(self, x):
        out = self.conv1(x)
        out = self.chomp1(out)
        out = self.relu1(out)
        out = self.dropout1(out)
        out = self.conv2(out)
        out = self.chomp2(out)
        out = self.relu2(out)
        out = self.dropout2(out)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)