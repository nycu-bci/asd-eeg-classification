# ---- EEG Spatio-Temporal Decoupled Network (ST-DecoupleNet) START -----------
import torch
import torch.nn as nn
import torch.nn.functional as F

class ST_DecoupleNet(nn.Module):
    def __init__(self, channel=15, timepoint=1000, sfreq=125, num_classes=2, tsne=False):
        super(ST_DecoupleNet, self).__init__()
        self.channel = int(channel)
        self.timepoint = int(timepoint)
        self.sfreq = sfreq
        self.tsne = tsne
        
        # 1. 空間過濾層 (學習通道間的空間連接)
        # 把 15 個通道的資訊壓縮到 16 個特徵空間中
        self.spatial_filter = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(self.channel, 1)),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.Dropout(0.5)
        )
        
        # 2. 多尺度時間提取 (處理時間序列特徵)
        # 強制將計算結果轉為 int，避免 PyTorch 初始化報錯
        k_size = int(max(1, sfreq // 2))
        padding_val = int(k_size // 2)
        
        self.temporal_extract = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=(1, k_size), padding=(0, padding_val), groups=16),
            nn.BatchNorm2d(32),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)), # 降採樣，減小 GRU 運算量
            nn.Dropout(0.5)
        )
        
        # 3. 序列處理層 (雙向 GRU)
        # input_size 為 temporal_extract 的輸出通道數 (32)
        self.gru = nn.GRU(
            input_size=32, 
            hidden_size=64, 
            num_layers=1, 
            batch_first=True, 
            bidirectional=True
        )
        
        # 4. 分類器
        self.ln = nn.LayerNorm(128) # 64 (hidden) * 2 (bidirectional) = 128
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Dropout(0.8),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        """
        Input x shape: (Batch, Channel, Timepoint)
        """
        B, C, T = x.shape
        
        # 轉換維度以符合 Conv2d: (B, 1, C, T)
        x_in = x.unsqueeze(1)
        
        # Step 1: 空間特徵提取
        x_spat = self.spatial_filter(x_in) # (B, 16, 1, T)
        
        # Step 2: 時間特徵提取
        x_temp = self.temporal_extract(x_spat) # (B, 32, 1, T_red)
        
        # Step 3: 準備 GRU 輸入 (B, Seq_Len, Feature)
        # 將資料壓平成 (B, T_red, 32)
        x_gru = x_temp.squeeze(2).permute(0, 2, 1)
        
        # Step 4: GRU 運算
        self.gru.flatten_parameters() # 提升效能與穩定性
        _, h_n = self.gru(x_gru)
        
        # 拼接雙向 GRU 的最後一個 Hidden State
        # h_n 結構為 (num_layers*num_dirs, B, hidden)
        # 我們取最後兩層的狀態進行拼接
        feat = torch.cat([h_n[-2, :, :], h_n[-1, :, :]], dim=1)
        feat = self.ln(feat)
        
        # --- t-SNE 分支 ---
        if self.tsne:
            return feat
            
        # Step 5: 分類
        logits = self.fc(feat)
        return F.log_softmax(logits, dim=1)

# ---- EEG Spatio-Temporal Decoupled Network END ------------------------------