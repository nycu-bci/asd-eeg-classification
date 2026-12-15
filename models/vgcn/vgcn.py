# ---- EEG Auto-Dimension VGCN START --------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool, global_max_pool

class VGCN(nn.Module):
    def __init__(self, channels=15, samples=1000, sfreq=250, num_classes=2, hidden_dim=64, downsample=10, tsne=False):
        super(VGCN, self).__init__()
        self.channels = channels
        self.tsne = tsne
        self.hidden_dim = hidden_dim
        
        # 1. 時間特徵提取 (使用 AdaptivePool 確保維度一致)
        self.time_extractor = nn.Sequential(
            nn.Conv1d(channels, channels * 4, kernel_size=31, stride=downsample, padding=15, groups=channels),
            nn.InstanceNorm1d(channels * 4),
            nn.ELU(),
            nn.Conv1d(channels * 4, channels * 8, kernel_size=15, stride=2, padding=7, groups=channels),
            nn.InstanceNorm1d(channels * 8),
            nn.ELU(),
            # 關鍵修正：強制將時間軸壓縮到固定長度 (例如 16)
            nn.AdaptiveAvgPool1d(16) 
        )
        
        # 自動計算節點特徵維度: 8 (倍率) * 16 (AdaptivePool) = 128
        self.node_feat_dim = 8 * 16
        
        # 2. GCN 層 (處理通道間關係)
        self.gcn1 = GCNConv(self.node_feat_dim, hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, hidden_dim)
        
        # 3. 分類器
        self.ln = nn.LayerNorm(hidden_dim * 2)
        self.fc = nn.Sequential(
            nn.Dropout(0.9), # 強化過擬合保護
            nn.Linear(hidden_dim * 2, num_classes)
        )

    def get_arctan_spatial_edges(self, x_raw, device):
        """利用 Eq. 3 建立通道間的 Arctan 權重圖"""
        B, C, T = x_raw.shape
        c_idx = torch.arange(C, device=device)
        u, v = torch.meshgrid(c_idx, c_idx, indexing='ij')
        mask = u < v
        edge_index = torch.stack([u[mask], v[mask]], dim=0)
        
        # 計算通道間電位差
        diff = x_raw[:, u[mask], :] - x_raw[:, v[mask], :]
        weights = torch.abs(torch.atan(diff / 1.0)).mean(dim=-1) 
        
        # 建立大圖 (Batch Offset)
        batch_offsets = torch.arange(B, device=device) * C
        edge_index_batch = (edge_index.unsqueeze(0) + batch_offsets.view(-1, 1, 1)).transpose(0, 1).reshape(2, -1)
        weights_batch = weights.reshape(-1)
        
        return edge_index_batch, weights_batch

    def forward(self, x_2d):
        B, C, S = x_2d.shape
        device = x_2d.device
        
        # 1. 建立通道圖 (Eq. 3)
        edge_index, edge_weight = self.get_arctan_spatial_edges(x_2d, device)
        
        # 2. 提取時間特徵: (B, C, S) -> (B, C*8, 16)
        x_feat = self.time_extractor(x_2d) 
        
        # 3. 重新排列以符合 GCN 節點輸入 (B*C, Node_Feat)
        # 先轉回 (B, C, 8, 16) 再合併後兩維
        x_feat = x_feat.view(B, C, 8, 16)
        nodes = x_feat.reshape(B * C, -1) # 這裡會剛好是 128 維
        
        # 4. GCN 運算
        h = F.elu(self.gcn1(nodes, edge_index, edge_weight))
        h = F.elu(self.gcn2(h, edge_index, edge_weight))
        
        # 5. 池化 (對通道 Pooling)
        batch_vec = torch.arange(B, device=device).repeat_interleave(C)
        avg_p = global_mean_pool(h, batch_vec)
        max_p = global_max_pool(h, batch_vec)
        
        feat = torch.cat([avg_p, max_p], dim=1)
        feat = self.ln(feat)
        
        if self.tsne:
            return feat
            
        return F.log_softmax(self.fc(feat), dim=1)
# ---- EEG Auto-Dimension VGCN END ----------------------------------------

# ---- EEG Freq-VGCN START ----------------------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class FreqVGCN(nn.Module):
    def __init__(self, channels=15, samples=1000, sfreq=250, num_classes=2, hidden_dim=64, tsne=False):
        super(FreqVGCN, self).__init__()
        self.channels = channels
        self.samples = samples
        self.tsne = tsne
        self.hidden_dim = hidden_dim
        
        # 1. 專門提取頻域特徵的濾波層 (仿照 EEGNet/ShallowNet)
        # 這裡使用較長的 kernel 以捕捉低頻 (Alpha/Beta) 資訊
        self.temporal_filter = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(1, 51), stride=(1, 1), padding=(0, 25), bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            # 空間濾波：整合通道間初步資訊
            nn.Conv2d(16, 32, kernel_size=(channels, 1), groups=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(),
            # 降採樣：減少圖節點數量，提升運算速度並提取深度頻域特徵
            nn.AvgPool2d(kernel_size=(1, 4), stride=(1, 4)) 
        )
        
        # 降採樣後的時間點數量
        self.pooled_samples = samples // 4
        
        # 2. 圖運算層 (針對提取後的特徵)
        self.node_embed = nn.Linear(32, hidden_dim) # 將 32 個 filter 的特徵映射回 hidden_dim
        self.conv1 = GCNConv(hidden_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        
        self.ln = nn.LayerNorm(hidden_dim * 2) 
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        self.dropout = nn.Dropout(0.5)

    def compute_spatial_graph(self, x_features):
        """
        x_features: (Batch, 32, 1, Pooled_Samples)
        我們在『通道壓縮後』的空間建立時間相關圖
        """
        batch_size, filters, _, n_ts = x_features.shape
        device = x_features.device
        
        # 建立時間連線 (Visibility Graph 邏輯)
        idx = torch.arange(n_ts).to(device)
        i, j = torch.meshgrid(idx, idx, indexing='ij')
        mask = (i < j) & (j - i < (n_ts // 5)) # 視窗縮小，對應降採樣後的長度
        i_flat, j_flat = i[mask], j[mask]
        
        edge_index = torch.stack([i_flat, j_flat], dim=0)
        
        # 計算權重：利用提取出的頻域 Embedding 計算相似度
        # 這比單純算電壓斜率更穩定
        val = x_features.squeeze(2).permute(0, 2, 1) # (Batch, n_ts, 32)
        v_i = val[:, i_flat, :]
        v_j = val[:, j_flat, :]
        
        # 使用餘弦相似度或歐氏距離作為圖的邊權重
        dist = torch.norm(v_i - v_j, dim=-1)
        edge_weights = torch.exp(-dist / (dist.std() + 1e-6))
        
        return edge_index, edge_weights

    def forward(self, x_2d):
        # x_2d: (Batch, Channels, Samples)
        batch_size = x_2d.shape[0]
        device = x_2d.device
        
        # 1. 頻域特徵提取 (Temporal + Spatial Filtering)
        x = x_2d.unsqueeze(1) # (B, 1, C, S)
        x_f = self.temporal_filter(x) # (B, 32, 1, S//4)
        
        # 2. 準備圖節點 (每個降採樣後的時間點就是一個節點)
        # (B, 32, 1, S_p) -> (B * S_p, 32)
        n_ts = x_f.shape[3]
        x_nodes = x_f.squeeze(2).permute(0, 2, 1).reshape(-1, 32)
        x_feat = self.node_embed(x_nodes) # (B * S_p, hidden_dim)
        
        # 3. 建立基於頻域 Embedding 的圖
        base_edge_index, edge_weights_batch = self.compute_spatial_graph(x_f)
        
        # 並行大圖化
        offsets = torch.arange(batch_size, device=device) * n_ts
        batch_edge_index = base_edge_index.unsqueeze(0) + offsets.view(-1, 1, 1)
        batch_edge_index = batch_edge_index.transpose(0, 1).reshape(2, -1)
        flat_weights = edge_weights_batch.reshape(-1)
        
        # 4. 圖卷積
        h = self.conv1(x_feat, batch_edge_index, flat_weights)
        h = F.elu(h)
        h = self.conv2(h, batch_edge_index, flat_weights)
        h = F.elu(h)
        
        # 5. Pooling
        h_reshaped = h.view(batch_size, n_ts, -1)
        x_mean = torch.mean(h_reshaped, dim=1)
        x_max = torch.max(h_reshaped, dim=1)[0]
        x_pooled = torch.cat([x_mean, x_max], dim=1)
        
        x_pooled = self.ln(x_pooled)

        if self.tsne:
            return x_pooled
        
        return F.log_softmax(self.fc(self.dropout(x_pooled)), dim=1)

# ---- EEG Freq-VGCN END ----------------------------------------------------------------------------

# ---- EEG Ultimate Anti-Overfit Freq-VGCN (Dynamic Batch Fix) START ------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class BalancedMultiScaleVGCN(nn.Module):
    def __init__(self, channels=15, samples=1000, sfreq=250, num_classes=2, hidden_dim=32, downsample=8, tsne=False):
        super(BalancedMultiScaleVGCN, self).__init__()
        self.channels = channels
        self.samples = samples
        self.tsne = tsne
        self.hidden_dim = hidden_dim
        self.downsample = downsample
        
        # 1. 時間濾波 (維持精簡結構)
        self.kernels = [51, 15]
        self.temporal_filters = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(1, 4, kernel_size=(1, k), padding=(0, k//2), bias=False),
                # 這裡改用 InstanceNorm2d，它在 Batch=1 時依然穩定
                nn.InstanceNorm2d(4, affine=True),
                nn.ELU(),
                nn.Dropout2d(0.2)
            ) for k in self.kernels
        ])
        
        # 2. 空間整合
        self.spatial_integration = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=(channels, 1), bias=False),
            nn.InstanceNorm2d(16, affine=True),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, self.downsample), stride=(1, self.downsample)) if self.downsample > 1 else nn.Identity(),
            nn.Dropout(0.3)
        )
        
        # 3. GCN 結構
        self.gcn1 = GCNConv(16, hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, hidden_dim)

        # 4. 分類層 (核心修正：改用 LayerNorm 徹底避免 Batch=1 崩潰)
        self.ln = nn.LayerNorm(hidden_dim * 2)
        self.fc_linear1 = nn.Linear(hidden_dim * 2, hidden_dim // 2)
        self.fc_ln = nn.LayerNorm(hidden_dim // 2) # 取代 BatchNorm1d
        self.fc_linear2 = nn.Linear(hidden_dim // 2, num_classes)
        self.dropout_fc = nn.Dropout(0.8)

    def compute_visibility_graph_single(self, x_in, device):
        if x_in.dim() == 4:
            x_in = x_in.reshape(x_in.shape[0], x_in.shape[1], -1)
            
        batch_size, feat_dim, n_ts = x_in.shape
        idx = torch.arange(n_ts).to(device)
        i, j = torch.meshgrid(idx, idx, indexing='ij')
        
        mask = (i < j) & (j - i < 12) & ((j - i) % 2 == 0)
        edge_index = torch.stack([i[mask], j[mask]], dim=0)
        
        v = x_in.permute(0, 2, 1) 
        dist = torch.norm(v[:, i[mask], :] - v[:, j[mask], :], dim=-1) 

        if self.training:
            # DropEdge 隨機性
            edge_mask = torch.rand(edge_index.shape[1], device=device) > 0.15
            edge_index = edge_index[:, edge_mask]
            dist = dist[:, edge_mask]
            dist = dist * (1 + 0.08 * torch.randn_like(dist))
            
        edge_weights = torch.exp(-dist / (dist.std() + 1e-6))
        return edge_index, edge_weights

    def forward(self, x_2d):
        # 動態獲取目前的 Batch Size (處理最後一筆數據)
        curr_batch_size = x_2d.shape[0]
        device = x_2d.device
        x = x_2d.unsqueeze(1) if x_2d.dim() == 3 else x_2d
        
        t_feats = []
        for f in self.temporal_filters:
            t_feats.append(f(x))
        
        combined_t = torch.cat(t_feats, dim=1) 
        x_s = self.spatial_integration(combined_t) 
        x_f = x_s.reshape(curr_batch_size, 16, -1)
        n_ts = x_f.shape[2]
        
        e_idx, e_w = self.compute_visibility_graph_single(x_f, device)
        
        # 並行大圖偏移計算
        offsets = torch.arange(curr_batch_size, device=device) * n_ts
        batch_edge_idx = (e_idx.unsqueeze(0) + offsets.view(-1, 1, 1)).transpose(0, 1).reshape(2, -1)
        
        nodes = x_f.permute(0, 2, 1).reshape(-1, 16)
        
        # GCN 
        h = F.elu(self.gcn1(nodes, batch_edge_idx, e_w.reshape(-1)))
        h = F.dropout(h, p=0.5, training=self.training)
        h = F.elu(self.gcn2(h, batch_edge_idx, e_w.reshape(-1)))
        
        # 5. 池化
        h_reshaped = h.view(curr_batch_size, n_ts, -1)
        pooled = torch.cat([h_reshaped.mean(1), h_reshaped.max(1)[0]], dim=1)
        
        # 6. 分類層 (LayerNorm 運算)
        x_final = self.ln(pooled)
        if self.tsne: return x_final
        
        # FC Block
        x_final = self.fc_linear1(x_final)
        x_final = self.fc_ln(x_final) # 使用 LayerNorm 取代 BatchNorm
        x_final = F.elu(x_final)
        x_final = self.dropout_fc(x_final)
        return F.log_softmax(self.fc_linear2(x_final), dim=1)
# ---- EEG Ultimate Anti-Overfit Freq-VGCN (Dynamic Batch Fix) END ------------------