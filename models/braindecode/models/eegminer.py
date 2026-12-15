from functools import partial
import torch
from torch import nn
from einops.layers.torch import Rearrange

from models.braindecode.modules.filter import GeneralizedGaussianFilter
from models.braindecode.functional.functions import plv_time

_eeg_miner_methods = ["mag", "corr", "plv"]

class EEGMiner(nn.Module):  # 🌟 純淨的 nn.Module，徹底割捨官方 Bug 父類別
    r"""EEGMiner customized with original parameter names, dynamic dim checker, and t-SNE pipeline."""

    def __init__(
        self,
        channels,          # 原廠/Wrapper 參數名：通道數
        samples,           # 原廠/Wrapper 參數名：時間點數
        n_classes=2,       # 原廠/Wrapper 參數名：類別數
        sfreq=125,         # 原廠/Wrapper 參數名：採樣頻率
        tsne=False,        # 原廠/Wrapper 參數名：t-SNE 旗標
        method="plv",      # 提取方法 ("plv", "corr", "mag")
        filter_f_mean=(23.0, 23.0),
        filter_bandwidth=(44.0, 44.0),
        filter_shape=(2.0, 2.0),
        group_delay=(20.0, 20.0),
        clamp_f_mean=(1.0, 45.0),
    ):
        super().__init__()

        # 🌟 內部成員變數與原廠名稱完美對齊
        self.n_chans = channels
        self.n_times = samples
        self.n_outputs = n_classes
        self.sfreq = sfreq
        self.tsne = tsne
        self.channels = channels  # 提供給 dim_checker 使用
        self.method = method.lower()

        # 初始化濾波參數
        self.filter_f_mean = filter_f_mean
        self.filter_bandwidth = filter_bandwidth
        self.filter_shape = filter_shape
        self.n_filters = len(self.filter_f_mean)
        self.group_delay = group_delay
        self.clamp_f_mean = clamp_f_mean

        if self.method not in _eeg_miner_methods:
            raise ValueError(
                f"The method {self.method} is not one of the valid options"
                f" {_eeg_miner_methods}"
            )

        if self.method == "mag" or self.method == "corr":
            inverse_fourier = True
            in_channels = self.n_chans
            out_channels = self.n_chans * self.n_filters
        else:
            inverse_fourier = False
            in_channels = 1
            out_channels = 1 * self.n_filters

        # 廣義高斯濾波器
        self.filter = GeneralizedGaussianFilter(
            in_channels=in_channels,
            out_channels=out_channels,
            sequence_length=self.n_times,
            sample_rate=self.sfreq,
            f_mean=self.filter_f_mean,
            bandwidth=self.filter_bandwidth,
            shape=self.filter_shape,
            affine_group_delay=False,
            inverse_fourier=inverse_fourier,
            group_delay=self.group_delay,
            clamp_f_mean=self.clamp_f_mean,
        )

        # 根據模式分流特徵提取
        if self.method == "mag":
            self.method_forward = self._apply_mag_forward
            self.n_features = self.n_chans * self.n_filters
            self.ensure_dim = nn.Identity()
        elif self.method == "corr":
            self.method_forward = partial(
                self._apply_corr_forward,
                n_chans=self.n_chans,
                n_filters=self.n_filters,
                n_times=self.n_times,
            )
            self.n_features = self.n_filters * self.n_chans * (self.n_chans - 1) // 2
            self.ensure_dim = nn.Identity()
        elif self.method == "plv":
            self.method_forward = partial(self._apply_plv, n_chans=self.n_chans)
            self.ensure_dim = Rearrange("... d -> ... 1 d")
            self.n_features = (self.n_filters * self.n_chans * (self.n_chans - 1)) // 2

        self.flatten_layer = nn.Flatten()
        
        # 分類器層（無參數的 BatchNorm1d + Linear 分類頭）
        self.batch_layer = nn.BatchNorm1d(self.n_features, affine=False)
        self.final_layer = nn.Linear(self.n_features, self.n_outputs)
        nn.init.zeros_(self.final_layer.bias)

    def dim_checker(self, x):
        # 🌟【維度防禦】：如果輸入是 [Batch, 1, Channels, Time] 這種 4D 形狀
        # 強行把 index=1 的那個 1 擠掉，還原成原廠最愛的 3D: [Batch, Channels, Time]
        if x.ndim == 4 and x.shape[1] == 1:
            x = x.squeeze(1)

        # EEGMiner 的原生維度期望就是 [Batch, Channels, Time]，所以如果時間軸在中間，則進行 permute
        if x.shape[-1] == self.channels:
            x = x.permute(0, 2, 1)

        return x

    def forward(self, x):
        # 1. 通過維度防線，確保為標準 3D [Batch, Channels, Time]
        x = self.dim_checker(x)
        
        batch = x.shape[0]
        x = self.ensure_dim(x)
        
        # 2. 廣義高斯濾波
        x = self.filter(x)

        # 3. 特徵提取 (mag, corr, 或 plv)
        x = self.method_forward(x=x, batch=batch)
        
        # 4. 特徵燙平
        x = x.reshape(batch, self.n_features)
        
        # 🌟 修正後的歸一化處理邏輯
        if batch > 1:
            # 只有在 Batch Size > 1 時才進行 BatchNorm 統計計算
            x = self.batch_layer(x)
        else:
            # 當 batch=1 時，跳過 BatchNorm，直接使用原始特徵
            # 這能保證你的資料 100% 被保留，且不會觸發崩潰
            pass
        
        # 🌟 核心分流點
        if self.tsne:
            # 此時 x 已經是經由 batch_layer 處理過的（或者 batch=1 的原始特徵）
            return x
        else:
            # 🎯 正常訓練模式
            logits = self.final_layer(x)
            return logits

    @staticmethod
    def _apply_mag_forward(x, batch=None):
        x = x * x
        x = x.mean(dim=-1)
        x = torch.sqrt(x)
        return x

    @staticmethod
    def _apply_corr_forward(
        x, batch, n_chans, n_filters, n_times, epilson: float = 1e-6
    ):
        x = x.reshape(batch, n_chans, n_filters, n_times).transpose(-3, -2)
        x = (x - x.mean(dim=-1, keepdim=True)) / torch.sqrt(
            x.var(dim=-1, keepdim=True) + epilson
        )
        x = torch.matmul(x, x.transpose(-2, -1)) / x.shape[-1]
        x = x.permute(0, 2, 3, 1)
        x = x.abs()

        triu = torch.triu_indices(n_chans, n_chans, 1)
        x = x[:, triu[0], triu[1], :]
        return x

    @staticmethod
    def _apply_plv(x, n_chans, batch=None):
        # Compute PLV connectivity
        # x -> (batch, electrodes, electrodes, filters)
        x = x.transpose(-4, -3)  # swap electrodes and filters
        # adjusting to compute the plv
        x = plv_time(x, forward_fourier=False)
        # batch, number of filters, connectivity matrix
        # [batch, n_filters, chans, chans]
        x = x.permute(0, 2, 3, 1)
        # [batch, chans, chans, n_filters]

        # Get upper triu of symmetric connectivity matrix
        triu = torch.triu_indices(n_chans, n_chans, 1)
        x = x[:, triu[0], triu[1], :]
        return x