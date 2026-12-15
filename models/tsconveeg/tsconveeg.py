"""
The implementation of spatial modules, self-attention (SA) and graph attention (GA).
It's a consice and simple use of channel-wise attention / graph.

! please install torch_geometric and insert the following code in nice_stand.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch_geometric.nn import GATConv

from .eeg_encoder import PatchEmbedding, FlattenHead, ClassificationHead

class channel_attention(nn.Module):
    def __init__(self, sequence_num=250, inter=30):
        super(channel_attention, self).__init__()
        self.sequence_num = sequence_num
        self.inter = inter
        self.extract_sequence = int(self.sequence_num / self.inter)  # You could choose to do that for less computation

        self.query = nn.Sequential(
            nn.Linear(64, 64),
            nn.LayerNorm(64), 
            nn.Dropout(0.3)
        )
        self.key = nn.Sequential(
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.Dropout(0.3)
        )

        self.projection = nn.Sequential(
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.Dropout(0.3),
        )

        self.drop_out = nn.Dropout(0)
        self.pooling = nn.AvgPool2d(kernel_size=(1, self.inter), stride=(1, self.inter))

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        temp = rearrange(x, 'b o c s->b o s c')
        temp_query = rearrange(self.query(temp), 'b o s c -> b o c s')
        temp_key = rearrange(self.key(temp), 'b o s c -> b o c s')

        channel_query = temp_query
        channel_key = temp_key

        scaling = self.extract_sequence ** (1 / 2)

        channel_atten = torch.einsum('b o c s, b o m s -> b o c m', channel_query, channel_key) / scaling

        channel_atten_score = F.softmax(channel_atten, dim=-1)
        channel_atten_score = self.drop_out(channel_atten_score)

        out = torch.einsum('b o c s, b o c m -> b o c s', x, channel_atten_score)

        out = rearrange(out, 'b o c s -> b o s c')
        out = self.projection(out)
        out = rearrange(out, 'b o s c -> b o c s')
        return out


from torch_geometric.nn import GATConv
class EEG_GAT(nn.Module):
    def __init__(self, in_channels, out_channels, num_channels):
        super(EEG_GAT, self).__init__()
        self.conv1 = GATConv(in_channels=in_channels, out_channels=out_channels, heads=1)
        self.num_channels = num_channels
        
        # 動態建立 edge_index
        edges = [(i, j) for i in range(num_channels) for j in range(num_channels) if i != j]
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        self.register_buffer('edge_index', edge_index) # 使用 register_buffer 確保在 GPU 間移動時自動同步

    def forward(self, x):
        # x: [Batch, 1, Channels, Samples]
        b, _, c, s = x.size()
        x = x.view(b * c, s)
        x = self.conv1(x, self.edge_index)
        x = x.view(b, 1, c, -1)
        return x


class TSConvEEG(nn.Module):
    def __init__(self, channels=64, samples=250, n_classes=2, sfreq=125, tsne=False, emb_size=40, **kwargs):
        super(TSConvEEG, self).__init__()
        self.tsne = tsne
        
        # 1. 定義模組
        self.gat = EEG_GAT(in_channels=samples, out_channels=samples, num_channels=channels)
        self.dropout = nn.Dropout(0.3)
        self.patch_embedding = PatchEmbedding(emb_size=emb_size)
        self.flatten = nn.Flatten() # 直接使用 nn.Flatten() 取代之前的 FlattenHead

        # 2. 自動推導維度
        with torch.no_grad():
            dummy_input = torch.zeros(1, 1, channels, samples)
            dummy_out = self.gat(dummy_input)
            dummy_out = self.dropout(dummy_out)
            dummy_out = self.patch_embedding(dummy_out)
            dummy_out = self.flatten(dummy_out)
            flattened_dim = dummy_out.shape[1]
        
        # 3. 動態設定 ClassificationHead
        self.classification_head = ClassificationHead(input_dim=flattened_dim, n_classes=n_classes)

    def forward(self, x):
        # x shape: [Batch, 1, Channels, Samples]
        x = self.gat(x)
        x = self.dropout(x)
        x = self.patch_embedding(x)
        x = self.flatten(x)
        
        # 取得特徵與分類結果
        features, logits = self.classification_head(x)
        
        if self.tsne:
            return features # 用於繪製 t-SNE
            
        return logits # 用於訓練 Loss