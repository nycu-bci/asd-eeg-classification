import torch
import torch.nn as nn

class C_CTNet(nn.Module):
    def __init__(self, channel=15, timepoint=1000, sfreq=125, num_classes=2, tsne=False):
        super(C_CTNet, self).__init__()
        self.tsne = tsne
        self.channel = channel
        self.timepoint = timepoint
        self.sfreq = sfreq

        # --- 1. Convolution Module ---
        
        # [動態 1] Temporal Convolution (時間卷積)
        # 目的：捕捉頻譜特徵。卷積核長度設為 sfreq // 2 (即 0.5 秒窗口)
        k_t = int(self.sfreq // 2)
        p_t = int(k_t // 2)
        
        self.temporal_conv = nn.Sequential(
            # 這裡的 kernel_size 原本可能因為傳入的 sfreq 是 float 而報錯
            nn.Conv2d(1, 16, kernel_size=(1, k_t), stride=(1, 1), padding=(0, p_t)),
            nn.BatchNorm2d(16),
            nn.ELU()
        )
        
        # [動態 2] Depthwise Convolution (深度空間卷積)
        # 目的：空間解耦。核高度隨 channel (11 或 15) 動態調整，一次掃描所有通道
        # groups 設為 16 確保每個時間濾波器獨立處理空間特徵
        self.depthwise_conv = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=(channel, 1), groups=16, bias=False),
            nn.BatchNorm2d(32),
            nn.ELU()
        )
        
        # [動態 3] Spatio-Temporal Integration (時空整合與池化)
        # 目的：整合空間特徵並壓縮序列。
        # k_s 隨 sfreq 連動 (捕捉約 0.125 秒資訊)；pool_factor 隨 timepoint 連動 (目標輸出 ~125 點)
        k_s = int(max(4, self.sfreq // 8))
        p_s = int(k_s // 2)
        pool_factor = int(max(2, self.timepoint // 125))
        
        self.spatio_temporal_conv = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(1, k_s), stride=(1, 1), padding=(0, k_s // 2)),
            nn.BatchNorm2d(32),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, pool_factor), stride=(1, pool_factor)) 
        )

        # --- 2. Transformer Block Module ---
        # 捕捉全局長程依賴關係
        feature_dim = 32 
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim, 
            nhead=8, 
            dim_feedforward=128, 
            activation='relu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=4)

        # --- 3. 自動尺寸推導 ---
        # 根據傳入參數自動計算展平後的維度，防止 Linear 層報錯
        self.flatten_size = self._get_flatten_size()
        
        # --- 4. Classification Module ---
        self.fc = nn.Sequential(
            nn.Linear(self.flatten_size, 64),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )

    def _get_flatten_size(self):
        """ 模擬運算以自動獲取分類層輸入維度 """
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.channel, self.timepoint)
            x = self.temporal_conv(dummy)
            x = self.depthwise_conv(x)
            x = self.spatio_temporal_conv(x)
            # x shape: [Batch, 32, 1, T_processed]
            return x.shape[1] * x.shape[3]

    def forward(self, x):
        # 輸入 x: (Batch, Channel, Timepoint)
        if x.dim() == 3:
            x = x.unsqueeze(1) # -> (Batch, 1, Channel, Timepoint)
        
        # 1. 時間域特徵提取
        x = self.temporal_conv(x)
        
        # 2. 空間域特耦 (一次看 11 或 15 個通道)
        x = self.depthwise_conv(x)
        
        # 3. 時空特徵整合與降採樣
        x = self.spatio_temporal_conv(x)
        
        # 4. 轉換維度以符合 Transformer 輸入 (Batch, SeqLen, FeatureDim)
        x = x.squeeze(2).permute(0, 2, 1) 
        
        # 5. 全局自注意力學習
        x = self.transformer_encoder(x)
        
        # 6. 特徵展平
        feat = x.reshape(x.size(0), -1)
        
        # 7. 分類輸出
        logits = self.fc(feat)
        
        if self.tsne:
            return feat
        return logits