import numpy as np
import math
import torch.nn as nn
import torch.nn.functional as F
import torch

# ---- ASD EEGNet Layer START --------------------------------------
class ASDEEGNetLayer(nn.Module):
    def __init__(self, channels, samples, target_freq=10.0, sfreq=125, n_classes=2, F1=8, F2=16, D=2, as_layer=True, tsne=False, use_interaction=False):
        super().__init__()

        self.tp = samples
        self.ch = channels
        self.sf = sfreq
        self.n_class = n_classes
        self.half_sf = math.floor(self.sf / 2)

        self.F1 = F1
        self.F2 = F2
        self.D = D

        self.conv1 = nn.Sequential(
            nn.Conv2d(1, self.F1, (1, self.half_sf), padding='valid', bias=False), 
            nn.BatchNorm2d(self.F1)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(self.F1, self.D * self.F1, (self.ch, 1), groups=self.F1, bias=False),
            nn.BatchNorm2d(self.D * self.F1),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),  
            nn.Dropout(0.5)  
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(self.D * self.F1, self.D * self.F1, (1, math.floor(self.half_sf / 4)), padding='valid',
                      groups=self.D * self.F1, bias=False),
            nn.Conv2d(self.D * self.F1, self.F2, (1, 1), bias=False),
            nn.BatchNorm2d(self.F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)), 
            nn.Dropout(0.5)
        )

        self.fc_inSize = self._get_size(self.ch, self.tp)[1]
        self.classifier = nn.Linear(self.fc_inSize, self.n_class, bias=True)

        self.as_layer = as_layer
        self.tsne = tsne

    def forward(self, x):
        if len(x.shape) != 4:
            x = x.unsqueeze(1)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)

        features = x.view(x.size()[0], -1)
        if self.as_layer or self.tsne:
            return features
        return self.classifier(features)

    def _get_size(self, ch, tsamp):
        data = torch.ones((1, 1, ch, tsamp))
        x = self.conv1(data)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size()[0], -1)
        return x.size()

class ASDEEGNetWithBandLayer(nn.Module):
    def __init__(self, channels, samples, target_freq=10.0, sfreq=125, n_classes=2, F1=8, F2=16, D=2, as_layer=True, tsne=False, use_interaction=False):
        super().__init__()

        self.tp = samples
        self.ch = channels
        self.sf = sfreq
        self.n_class = n_classes
        
        # 1. 動態計算時間卷積核長度
        self.tkerLen = max(2, int(self.sf / target_freq))
        
        self.F1 = F1
        self.F2 = F2
        self.D = D

        # 第一層：時間卷積。使用 padding='same' 模式 (即 padding=tkerLen//2) 避免長度過快縮減
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, self.F1, (1, self.tkerLen), padding=(0, self.tkerLen // 2), bias=False), 
            nn.BatchNorm2d(self.F1)
        )

        # 第二層：深度卷積
        # 調整池化：給予一個合理的下限值，避免高頻時池化過度
        p1 = 4 if target_freq > 10 else 8 # 高頻用小池化，低頻用大池化
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(self.F1, self.D * self.F1, (self.ch, 1), groups=self.F1, bias=False),
            nn.BatchNorm2d(self.D * self.F1),
            nn.ELU(),
            nn.AvgPool2d((1, p1)), 
            nn.Dropout(0.5)
        )

        # 第三層：可分離卷積
        # 這裡的池化通常固定或微調即可
        p2 = 8 if target_freq > 10 else 16
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(self.D * self.F1, self.D * self.F1, (1, max(2, self.tkerLen // 4)), 
                      padding=(0, max(2, self.tkerLen // 4) // 2), groups=self.D * self.F1, bias=False),
            nn.Conv2d(self.D * self.F1, self.F2, (1, 1), bias=False),
            nn.BatchNorm2d(self.F2),
            nn.ELU(),
            nn.AvgPool2d((1, p2)), 
            nn.Dropout(0.5)
        )

        # 自動計算輸出大小，並加入防錯機制
        self.fc_inSize = self._get_size(self.ch, self.tp)[1]
        
        self.classifier = nn.Linear(self.fc_inSize, self.n_class, bias=True)
        self.as_layer = as_layer
        self.tsne = tsne

    def forward(self, x):
        if len(x.shape) != 4: x = x.unsqueeze(1)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        
        features = x.view(x.size()[0], -1)
        if self.as_layer or self.tsne:
            return features
        return self.classifier(features)

    def _get_size(self, ch, tsamp):
        data = torch.ones((1, 1, ch, tsamp))
        with torch.no_grad():
            x = self.conv1(data)
            x = self.conv2(x)
            x = self.conv3(x)
            # 檢查維度是否為 0
            if x.numel() == 0:
                raise RuntimeError(f"EEGNetLayer 輸出維度歸零！請檢查池化參數。目前頻率: {self.tkerLen}")
            x = x.view(x.size()[0], -1)
        return x.size()
# ---- ASD EEGNet Layer END ----------------------------------------

# ---- ASD SCCNet Layer START --------------------------------------
class ASDSCCNetLayer(nn.Module):
    def __init__(self, channels, samples, target_freq=10.0, sfreq=125.0, n_classes=2, Nu=None, Nt=1, Nc=20, dropoutRate=0.5, as_layer=True, tsne=False, use_interaction=False):
        super().__init__()
        Nu = channels if Nu is None else Nu

        self.fs1 = int(math.floor(sfreq * 0.1))

        self.conv1 = nn.Conv2d(1, Nu, (channels, Nt))
        self.Bn1 = nn.BatchNorm2d(Nu)
        self.conv2 = nn.Conv2d(Nu, Nc, (1, int(self.fs1)), padding=(0, int(self.fs1 / 2)))
        self.Bn2 = nn.BatchNorm2d(Nc)

        self.Drop1 = nn.Dropout(dropoutRate)
        self.AvgPool1 = nn.AvgPool2d((1, int(sfreq / 2)), stride=(1, int(self.fs1)))
        self.fc_inSize = self.get_size(channels, samples)[1]
        self.classifier = nn.Linear(self.fc_inSize, n_classes, bias=True)

        self.as_layer = as_layer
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
        
        if self.as_layer or self.tsne:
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
    
class ASDSCCNetWithBandWithInterLayer(nn.Module):
    def __init__(self, channels, samples, target_freq=10.0, sfreq=125.0, n_classes=2, Nt=1, dropoutRate=0.5, use_interaction=False, as_layer=True, tsne=False):
        super().__init__()
        
        # --- 頻段連動參數設計 ---
        # 1. Nc (時間濾波器數)：高頻需要更多濾波器來應對低訊噪比
        self.Nc = int(10 + (target_freq * 0.75)) 
        
        # 2. Nu (空間互動組件數)：維持 Nc 的 1.5 倍，確保空間特徵表達力
        self.Nu = int(self.Nc * 1.5)
        
        # 3. fs1 (時間卷積核)：涵蓋目標頻率的一個週期
        self.fs1 = max(2, int(sfreq / target_freq))
        
        # 4. 池化參數：頻率越低，視窗越長 (例如 10Hz -> 0.5s 視窗；40Hz -> 0.125s 視窗)
        # 這裡設定 pool_tLen 為目標週期長的 2.5 倍，以穩定 Log-Power 計算
        self.pool_tLen = int(self.fs1 * 2.5)
        self.pool_tStep = max(1, int(self.pool_tLen / 4))

        # --- 網路架構 ---
        # 空間投影 (捕捉腦區互動)
        self.conv1 = nn.Conv2d(1, self.Nu, (channels, Nt))
        self.Bn1 = nn.BatchNorm2d(self.Nu)

        # 腦區互動注意力 (Gate)
        self.interaction_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.Nu, self.Nu // 2),
            nn.ReLU(),
            nn.Linear(self.Nu // 2, self.Nu),
            nn.Sigmoid()
        )

        # 時間卷積 (頻段濾波)
        self.conv2 = nn.Conv2d(self.Nu, self.Nc, (1, self.fs1), padding=(0, self.fs1 // 2))
        self.Bn2 = nn.BatchNorm2d(self.Nc)

        self.Drop1 = nn.Dropout(dropoutRate)
        self.AvgPool1 = nn.AvgPool2d((1, self.pool_tLen), stride=(1, self.pool_tStep))
        
        # 自動計算展開後的特徵長度
        self.fc_inSize = self.get_size(channels, samples)[1]
        self.classifier = nn.Linear(self.fc_inSize, n_classes, bias=True)

        self.use_interaction = use_interaction
        self.as_layer = as_layer
        self.tsne = tsne

    def forward(self, x):
        if len(x.shape) != 4:
            x = x.unsqueeze(1)

        # 腦區空間投影與互動
        x = self.conv1(x) 
        x = self.Bn1(x)
        
        # 動態調整各腦區組件權重
        if self.use_interaction:
            attn_weights = self.interaction_gate(x).unsqueeze(-1).unsqueeze(-1)
            x = x * attn_weights 

        # 頻段時間濾波與能量提取
        x = self.conv2(x)
        x = self.Bn2(x)

        x = x ** 2
        x = self.Drop1(x)
        x = self.AvgPool1(x)
        
        x = torch.log(x + 1e-6)
        
        features = x.view(x.size()[0], -1)
        
        if self.as_layer or self.tsne:
            return features
        
        return self.classifier(features)

    def get_size(self, C, N):
        data = torch.ones((1, 1, C, N))
        with torch.no_grad():
            x = self.conv1(data)
            x = x * torch.ones((1, self.Nu, 1, 1))
            x = self.conv2(x)
            x = self.AvgPool1(x)
        return x.view(x.size()[0], -1).size()
# ---- ASD SCCNet Layer END ----------------------------------------

# ---- ASD ShallowConvNet Layer START ------------------------------
class ASDShallowConvNetWithBandLayer(nn.Module):
    def __init__(self, channels, samples, n_classes=2, target_freq=10.0, NS=40, batch_norm=True, dropRate=0.25, sfreq=125, as_layer=True, tsne=False, use_interaction=False):
        super().__init__()

        # --- 參數連動邏輯 ---
        # 1. 時間卷積核：剛好涵蓋該頻率的一個週期
        tkerLen = int(sfreq / target_freq)
        
        # 2. NT (濾波器數量)：隨頻率稍微遞增，捕捉高頻雜訊中的細節
        # 低頻 (10Hz) -> 20, 高頻 (40Hz) -> 40
        NT = int(10 + (target_freq * 0.75))
        
        # 3. 池化視窗連動：
        # 低頻需要較長視窗來穩定計算 Log-Power；高頻需要較短視窗保留時間解析度
        # 邏輯：頻率越高，池化越短
        pool_tLen = int(sfreq / (target_freq * 0.5)) # 例如 10Hz -> 25 samples
        pool_tStep = max(1, int(pool_tLen / 5))      # 保持重疊率
        
        # --- 網路架構 ---
        self.conv1 = nn.Conv2d(1, NT, (1, tkerLen), bias=False)
        self.conv2 = nn.Conv2d(NT, NS, (channels, 1), bias=False)
        self.Bn1 = nn.BatchNorm2d(NS)
        self.AvgPool1 = nn.AvgPool2d((1, pool_tLen), stride=(1, pool_tStep))
        self.Drop1 = nn.Dropout(dropRate)
        
        # 自動計算展平後的維度
        self.fc_inSize = self.get_size(channels, samples)[1]
        self.classifier = nn.Linear(self.fc_inSize, n_classes, bias=True)
        
        self.as_layer = as_layer
        self.batch_norm = batch_norm
        self.tsne = tsne

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        if self.batch_norm:
            x = self.Bn1(x)
        x = x ** 2
        x = self.AvgPool1(x)
        x = torch.log(x)
        x = self.Drop1(x)
        
        features = x.view(x.size()[0], -1)
        if self.as_layer or self.tsne:
            return features
        
        output = self.classifier(features)
        return output
    
    def get_size(self, C, N):
        data = torch.ones((1, 1, C, N))
        x = self.conv1(data)
        x = self.conv2(x)
        x = self.AvgPool1(x)
        x = x.view(x.size()[0], -1)
        return x.size()
# ---- ASD ShallowConvNet Layer END --------------------------------

# ---- ASD FeatureAligner START ------------------------------------
class FeatureAligner(nn.Module):
    def __init__(self, in_features, embedded_size, n_classes):
        super().__init__()
        self.fc_embedded = nn.Linear(in_features, embedded_size)
        self.fc_classifier = nn.Linear(in_features, n_classes)

    def forward(self, x):
        x = x.flatten(1)
        return self.fc_embedded(x), self.fc_classifier(x)
# ---- ASD FeatureAligner END ---------------------------------------

# ---- ASD MultiBandStack START ---------------------------------------
class ASDMultiBandStack(nn.Module):
    def __init__(self, channels, samples, n_classes=2, sfreq=125, embedded_size=8,
                 layer0=ASDEEGNetLayer, freq_list0=None, use_interaction0=False,
                 layer1=ASDSCCNetLayer, freq_list1=None, use_interaction1=False
                ):
        super().__init__()
        
        # 1. 初始化 SCCNet 互動分支組
        self.branches0 = nn.ModuleList([
            layer0(channels=channels, samples=samples, target_freq=f, sfreq=sfreq, n_classes=n_classes, use_interaction=use_interaction0) 
            for f in freq_list0
        ])
        
        # 2. 初始化 ShallowConvNet 頻譜分支組
        self.branches1 = nn.ModuleList([
            layer1(channels=channels, samples=samples, target_freq=f, sfreq=sfreq, n_classes=n_classes, use_interaction=use_interaction1)
            for f in freq_list1
        ])

        # 3. 初始化對齊層 (自動計算各分支輸出維度並對齊至 embedded_size)
        self.aligners0 = nn.ModuleList([
            FeatureAligner(branch.fc_inSize, embedded_size, n_classes) 
            for branch in self.branches0
        ])
        
        self.aligners1 = nn.ModuleList([
            FeatureAligner(branch.fc_inSize, embedded_size, n_classes)
            for branch in self.branches1
        ])

    def forward(self, x):
        embedded_outputs = []
        class_outputs = []

        # 處理 SCC 互動分支
        for branch, aligner in zip(self.branches0, self.aligners0):
            feat = branch(x)
            emb, cls_out = aligner(feat)
            embedded_outputs.append(emb)
            class_outputs.append(cls_out)

        # 處理 Shallow 頻譜分支
        for branch, aligner in zip(self.branches1, self.aligners1):
            feat = branch(x)
            emb, cls_out = aligner(feat)
            embedded_outputs.append(emb)
            class_outputs.append(cls_out)

        # --- 修改處：使用 cat 串接所有特徵 ---
        # 假設有 4 個頻段，每個模型 2 個分支，總共 8 個分支
        # 維度會從 (Batch, 8) 變成長向量 (Batch, 8 * 8 = 64)
        consensus_emb = torch.cat(embedded_outputs, dim=1)

        return consensus_emb, class_outputs
# ---- ASD MultiBandStack END ---------------------------------------

# ---- ASD ASDMultiBranch START ---------------------------------------
class ASDMultiBranch(nn.Module):
    def __init__(self, channels, samples, n_classes=2, sfreq=125, embedded_size=8, tsne=False,
                 layer0=ASDEEGNetLayer, freq_list0=None, use_interaction0=False,
                 layer1=ASDSCCNetLayer, freq_list1=None, use_interaction1=False
                ):
        super().__init__()
        # 1. 維度檢查與自動補維
        self.dim_checker = lambda x: x.unsqueeze(1) if len(x.shape) != 4 else x
        
        # 2. 多頻段交互堆疊層 (整合了 SCC 與 Shallow 分支)
        self.stack = ASDMultiBandStack(
            n_classes=n_classes, 
            channels=channels, 
            samples=samples, 
            sfreq=sfreq,
            embedded_size=embedded_size,
            layer0=layer0, freq_list0=freq_list0, use_interaction0=use_interaction0,
            layer1=layer1, freq_list1=freq_list1, use_interaction1=use_interaction1
        )
        
        # --- 關鍵：計算串接後的總特徵長度 ---
        # 總長度 = 每個分支的 embedded_size * (頻段數 * 2 個模型)
        self.total_features = embedded_size * (len(freq_list0) + len(freq_list1))
        
        # 3. 分類頭與 t-SNE 控制
        self.classifier = nn.Linear(self.total_features, n_classes)
        self.Drop1 = nn.Dropout(0.4)
        self.tsne = tsne

    def forward(self, x):
        x = self.dim_checker(x)
        x = self.stack(x)
        
        # x 接收來自 Stack 的 (consensus_emb, class_outputs)
        x_output, branch_outputs = x
        
        # 進行 Dropout
        x_output = self.Drop1(x_output)
        
        # 根據 tsne 標記決定輸出
        if self.tsne:
            # 返回融合後的特徵向量 (Batch, embedded_size)
            features = x_output.view(x_output.size(0), -1)
            return features
        
        # 返回分類預測結果 (Batch, n_classes)
        x_output = self.classifier(x_output)
        return x_output

    def getParamsNum(self):
        return sum(p.numel() for p in self.parameters())
    
class ASDMultiBranchWithPrototype(nn.Module):
    def __init__(self, channels, samples, n_classes=2, sfreq=125, embedded_size=8, tsne=False, n_prototypes_per_class=3,
                 layer0=ASDEEGNetLayer, freq_list0=None, use_interaction0=False,
                 layer1=ASDSCCNetLayer, freq_list1=None, use_interaction1=False
                ):
        super().__init__()
        # 1. 維度檢查與自動補維
        self.dim_checker = lambda x: x.unsqueeze(1) if len(x.shape) != 4 else x
        
        # 2. 多頻段交互堆疊層 (整合了 SCC 與 Shallow 分支)
        self.stack = ASDMultiBandStack(
            n_classes=n_classes, 
            channels=channels, 
            samples=samples, 
            sfreq=sfreq,
            embedded_size=embedded_size,
            layer0=layer0, freq_list0=freq_list0, use_interaction0=use_interaction0,
            layer1=layer1, freq_list1=freq_list1, use_interaction1=use_interaction1
        )
        
        self.total_features = embedded_size * (len(freq_list0) + len(freq_list1)) * 2
        self.tsne = tsne
        self.n_prototypes = n_prototypes_per_class

        # --- 修改處：原型學習層 ---
        # 為每個類別（NT:0, ASD:1）定義多個原型中心
        # 形狀為 (2 類 * 每類 N 個原型, 特徵長度)
        self.prototypes = nn.Parameter(torch.randn(n_classes * self.n_prototypes, self.total_features))
        
        # 可學習的縮放因子，調整距離的敏感度（類似 SVM 的溫度參數）
        self.scale = nn.Parameter(torch.tensor(1.0))
        
        self.Drop1 = nn.Dropout(0.4)

    def forward(self, x):
        x = self.dim_checker(x)
        x_output, branch_outputs = self.stack(x) # x_output: (Batch, total_features)
        
        # 進行 Dropout
        x_output = self.Drop1(x_output)
        
        # 如果是為了跑 t-SNE，直接回傳特徵向量
        if self.tsne:
            return x_output.view(x_output.size(0), -1)

        # --- 核心：原型距離計算 ---
        # 1. 計算輸入特徵與所有原型的歐式距離 (Batch, n_classes * n_prototypes)
        # 距離越小表示越像該原型
        distances = torch.cdist(x_output, self.prototypes, p=2)
        
        # 2. 將距離轉換為相似度分數 (Logits)
        # 使用負距離，距離越短分數越高
        logits = -distances * self.scale
        
        # 3. 聚合原型分數：將屬於同一類別的多個原型分數取最大值 (Max-Pooling)
        # 只要樣本靠近「任何一個」ASD 原型，該類別的分數就會很高
        # nt_logits: 取前 n_prototypes 個的最大值
        # asd_logits: 取後 n_prototypes 個的最大值
        nt_logits = torch.max(logits[:, :self.n_prototypes], dim=1)[0]
        asd_logits = torch.max(logits[:, self.n_prototypes:], dim=1)[0]
        
        # 串接成最終的分類 Logits (Batch, 2)
        out = torch.stack([nt_logits, asd_logits], dim=1)
        
        return out

    def getParamsNum(self):
        return sum(p.numel() for p in self.parameters())
# ---- ASD ASDMultiBranch END ---------------------------------------

# ---- ShallowConvNet-SCCNet MultiBranch Network START --------------
def ASDShallowConvWithBandSCCWithBandWithInter_v0(channels, samples, n_classes=2, sfreq=125, embedded_size=8, tsne=False):
    return ASDMultiBranch(
        channels=channels, samples=samples, n_classes=n_classes, sfreq=sfreq, embedded_size=embedded_size, tsne=tsne,
        layer0=ASDShallowConvNetWithBandLayer, freq_list0=[6.0, 10.0], use_interaction0=False,
        layer1=ASDSCCNetWithBandWithInterLayer, freq_list1=[6.0, 10.0], use_interaction1=True
    )
    
def ASDShallowConvWithBandSCCWithBandWithInter_v1(channels, samples, n_classes=2, sfreq=125, embedded_size=8, tsne=False):
    return ASDMultiBranch(
        channels=channels, samples=samples, n_classes=n_classes, sfreq=sfreq, embedded_size=embedded_size, tsne=tsne,
        layer0=ASDShallowConvNetWithBandLayer, freq_list0=[4.0, 15.0], use_interaction0=False,
        layer1=ASDSCCNetWithBandWithInterLayer, freq_list1=[4.0, 15.0], use_interaction1=True
    )
# ---- SCCNet-ShallowConvNet MultiBranch Network END ------------------------------

# ---- EEGNet-SCCNet MultiBranch Network START ------------------------------
def ASDEEGSCC_v0(channels, samples, n_classes=2, sfreq=125, embedded_size=8, tsne=False):
    return ASDMultiBranch(
        channels=channels, samples=samples, n_classes=n_classes, sfreq=sfreq, embedded_size=embedded_size, tsne=tsne,
        layer0=ASDEEGNetLayer, freq_list0=[10.0], use_interaction0=False,
        layer1=ASDSCCNetLayer, freq_list1=[10.0], use_interaction1=False
    )
    
def ASDEEGEEG_v0(channels, samples, n_classes=2, sfreq=125, embedded_size=8, tsne=False):
    return ASDMultiBranch(
        channels=channels, samples=samples, n_classes=n_classes, sfreq=sfreq, embedded_size=embedded_size, tsne=tsne,
        layer0=ASDEEGNetLayer, freq_list0=[10.0], use_interaction0=False,
        layer1=ASDEEGNetLayer, freq_list1=[10.0], use_interaction1=False
    )
    
def ASDEEGWithBandEEGWithBand_v0(channels, samples, n_classes=2, sfreq=125, embedded_size=8, tsne=False):
    return ASDMultiBranch(
        channels=channels, samples=samples, n_classes=n_classes, sfreq=sfreq, embedded_size=embedded_size, tsne=tsne,
        layer0=ASDEEGNetLayer, freq_list0=[6.0], use_interaction0=False,
        layer1=ASDEEGNetLayer, freq_list1=[10.0], use_interaction1=False
    )
    
def ASDEEGWithBandEEGWithBand_v1(channels, samples, n_classes=2, sfreq=125, embedded_size=8, tsne=False):
    return ASDMultiBranch(
        channels=channels, samples=samples, n_classes=n_classes, sfreq=sfreq, embedded_size=embedded_size, tsne=tsne,
        layer0=ASDEEGNetLayer, freq_list0=[4.0], use_interaction0=False,
        layer1=ASDEEGNetLayer, freq_list1=[15.0], use_interaction1=False
    )
    
def ASDEEGWithBandSCCWithBand_v0(channels, samples, n_classes=2, sfreq=125, embedded_size=8, tsne=False):
    return ASDMultiBranch(
        channels=channels, samples=samples, n_classes=n_classes, sfreq=sfreq, embedded_size=embedded_size, tsne=tsne,
        layer0=ASDEEGNetWithBandLayer, freq_list0=[6.0, 10.0], use_interaction0=False,
        layer1=ASDSCCNetWithBandWithInterLayer, freq_list1=[6.0, 10.0], use_interaction1=False
    )
    
def ASDEEGWithBandSCCWithBand_v1(channels, samples, n_classes=2, sfreq=125, embedded_size=8, tsne=False):
    return ASDMultiBranch(
        channels=channels, samples=samples, n_classes=n_classes, sfreq=sfreq, embedded_size=embedded_size, tsne=tsne,
        layer0=ASDEEGNetWithBandLayer, freq_list0=[4.0, 15.0], use_interaction0=False,
        layer1=ASDSCCNetWithBandWithInterLayer, freq_list1=[4.0, 15.0], use_interaction1=False
    )

def ASDEEGWithBandSCCWithBandWithInter_v0(channels, samples, n_classes=2, sfreq=125, embedded_size=8, tsne=False):
    return ASDMultiBranch(
        channels=channels, samples=samples, n_classes=n_classes, sfreq=sfreq, embedded_size=embedded_size, tsne=tsne,
        layer0=ASDEEGNetWithBandLayer, freq_list0=[6.0, 10.0], use_interaction0=False,
        layer1=ASDSCCNetWithBandWithInterLayer, freq_list1=[6.0, 10.0], use_interaction1=True
    )
    
def ASDEEGWithBandSCCWithBandWithInter_v1(channels, samples, n_classes=2, sfreq=125, embedded_size=8, tsne=False):
    return ASDMultiBranch(
        channels=channels, samples=samples, n_classes=n_classes, sfreq=sfreq, embedded_size=embedded_size, tsne=tsne,
        layer0=ASDEEGNetWithBandLayer, freq_list0=[4.0, 15.0], use_interaction0=False,
        layer1=ASDSCCNetWithBandWithInterLayer, freq_list1=[4.0, 15.0], use_interaction1=True
    )
    
def ASDEEGWithBandSCCWithBandWithInter_v2(channels, samples, n_classes=2, sfreq=125, embedded_size=8, tsne=False):
    return ASDMultiBranch(
        channels=channels, samples=samples, n_classes=n_classes, sfreq=sfreq, embedded_size=embedded_size, tsne=tsne,
        layer0=ASDEEGNetWithBandLayer, freq_list0=[6.0, 10.0, 30.0], use_interaction0=False,
        layer1=ASDSCCNetWithBandWithInterLayer, freq_list1=[6.0, 10.0, 30.0], use_interaction1=True
    )
    
def ASDEEGWithBandSCCWithBandWithInter_v3(channels, samples, n_classes=2, sfreq=125, embedded_size=8, tsne=False):
    return ASDMultiBranch(
        channels=channels, samples=samples, n_classes=n_classes, sfreq=sfreq, embedded_size=embedded_size, tsne=tsne,
        layer0=ASDEEGNetWithBandLayer, freq_list0=[6.0, 10.0, 35.0], use_interaction0=False,
        layer1=ASDSCCNetWithBandWithInterLayer, freq_list1=[6.0, 10.0, 35.0], use_interaction1=True
    )
    
def ASDEEGWithBandSCCWithBandWithInter_v4(channels, samples, n_classes=2, sfreq=125, embedded_size=8, tsne=False):
    return ASDMultiBranch(
        channels=channels, samples=samples, n_classes=n_classes, sfreq=sfreq, embedded_size=embedded_size, tsne=tsne,
        layer0=ASDEEGNetWithBandLayer, freq_list0=[2.0, 7.0, 10.0], use_interaction0=False,
        layer1=ASDSCCNetWithBandWithInterLayer, freq_list1=[2.0, 7.0, 10.0], use_interaction1=True
    )
    
def ASDEEGWithBandSCCWithBandWithInterWithPrototype_v0(channels, samples, n_classes=2, sfreq=125, embedded_size=8, tsne=False, n_prototypes_per_class=3):
    return ASDMultiBranchWithPrototype(
        channels=channels, samples=samples, n_classes=n_classes, sfreq=sfreq, embedded_size=embedded_size, tsne=tsne, n_prototypes_per_class=3,
        layer0=ASDEEGNetWithBandLayer, freq_list0=[6.0, 10.0], use_interaction0=False,
        layer1=ASDSCCNetWithBandWithInterLayer, freq_list1=[6.0, 10.0], use_interaction1=True
    )
# ---- EEGNet-SCCNet MultiBranch Network END ------------------------------