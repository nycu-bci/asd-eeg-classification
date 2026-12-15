import numpy as np
import mne
import pandas as pd
from pathlib import Path
from datetime import datetime
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from scipy.stats import mode
import copy
import warnings

# 忽略不必要的警告
warnings.filterwarnings('ignore')

# ==========================================
# --- [1. 設定區] ---
# ==========================================
# 🚀 模式選擇：輸入 'paper' 使用 11 通道，輸入 'all' 使用 15 通道
channel_mode = 'all'  # 可以手動改為 'paper'

# 原始輸入路徑
# dataset_path = Path(r'/mnt/left/home/2024/poshiang/ADHD/dataset/DeepLearning_Ready/ADHD_SOFT_INS_WALK_DEFAULT')
# dataset_path = Path(r'/mnt/left/home/2024/poshiang/ADHD/dataset/DeepLearning_Ready_MyReplication/ADHD_MY_INS_DANCE_DEFAULT')
# dataset_path = Path(r'/mnt/left/home/2024/poshiang/ADHD/dataset/DeepLearning_Ready_FASTER/T3_soft_C101_E1111/ASD_SOFT_EXE_WALK_DEFAULT')
dataset_path = Path(r'/mnt/left/home/2024/poshiang/ADHD/dataset/DeepLearning_Ready_FASTER/T3_soft_C111_E1111/ASD_SOFT_INS_DANCE_DEFAULT')
# 實驗結果根目錄
output_root = Path(r'/mnt/left/home/2024/poshiang/ADHD/DeepLearning/experiment_results')

# --- 通道設定 ---
actual_ch_names = ['Fp1', 'Fp2', 'F3', 'Fz', 'F4', 'T7', 'C3', 'Cz', 'C4', 'T8', 'P3', 'Pz', 'P4', 'PO3', 'PO4']
paper_channels = ['Fp1', 'Fp2', 'F3', 'Fz', 'F4', 'C3', 'Cz', 'C4', 'P3', 'Pz', 'P4']

if channel_mode == 'paper':
    used_channels = paper_channels
    mode_label = "11chan_Paper"
else:
    used_channels = actual_ch_names
    mode_label = "15chan_All"

picks = [actual_ch_names.index(ch) for ch in used_channels]

# --- 輸出路徑處理 ---
grandparent_folder_name = dataset_path.parent.name
parent_folder_name = dataset_path.name
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_folder = output_root / grandparent_folder_name / f"{parent_folder_name}_{mode_label}_{timestamp}"
output_folder.mkdir(parents=True, exist_ok=True)

print(f"📂 數據來源: {parent_folder_name} | 模式: {mode_label}")
print(f"💾 結果將儲存至: {output_folder}")

# ==========================================
# --- [2. 載入數據] ---
# ==========================================
all_X, all_y, all_groups = [], [], []

class_map = {'Control': 0, 'ADHD': 1}
for class_name, label in class_map.items():
    class_dir = dataset_path / class_name
    npy_files = list(class_dir.glob("*.npy"))
    
    if not npy_files:
        continue

    for f in npy_files:
        # 動態根據 picks 載入通道
        data = np.load(f).astype('float32')[:, picks, :]
        all_X.append(data)
        all_y.append(np.full(data.shape[0], label))
        all_groups.append(np.full(data.shape[0], f.stem))

X = np.concatenate(all_X, axis=0)
y = np.concatenate(all_y, axis=0)
groups = np.concatenate(all_groups, axis=0)
X_filtered = X.astype('float64') # 原始數據或已濾波數據

print(f"✅ 載入完成！通道數: {X.shape[1]}, 總片段: {X.shape[0]}")

# ==========================================
# --- [3. 模型與交叉驗證] ---
# ==========================================
base_clf = Pipeline([
    ('CSP', CSP(n_components=8, reg='ledoit_wolf', log=True, norm_trace=True)),
    ('Select', SelectKBest(f_classif, k=6)),
    ('LDA', LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'))
])

outer_cv = LeaveOneGroupOut()
inner_cv = StratifiedGroupKFold(n_splits=5)
results_records = []

for train_idx, test_idx in outer_cv.split(X_filtered, y, groups):
    subject_id = groups[test_idx][0]
    true_label = y[test_idx][0]
    
    X_train, X_test = X_filtered[train_idx], X_filtered[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    # 內圈訓練 (Ensemble)
    ensemble_models = []
    for itrain_idx, _ in inner_cv.split(X_train, y_train, groups[train_idx]):
        model = copy.deepcopy(base_clf)
        model.fit(X_train[itrain_idx], y_train[itrain_idx])
        ensemble_models.append(model)
    
    # 片段投票
    all_preds = np.array([m.predict(X_test) for m in ensemble_models])
    voted_segments = mode(all_preds, axis=0, keepdims=True)[0].flatten()
    
    # 受試者投票
    subject_pred = mode(voted_segments, keepdims=True)[0][0]
    
    results_records.append({
        'Subject_ID': subject_id,
        'True_Class': "ADHD" if true_label == 1 else "Control",
        'Predicted_Class': "ADHD" if subject_pred == 1 else "Control",
        'Subject_Accuracy': 1 if subject_pred == true_label else 0,
        'Segment_Accuracy': np.mean(voted_segments == y_test)
    })

# ==========================================
# --- [4. 統計與存檔] ---
# ==========================================
df = pd.DataFrame(results_records)
summary = {
    'Sub_All': df['Subject_Accuracy'].mean(),
    'Sub_Ctrl': df[df['True_Class'] == 'Control']['Subject_Accuracy'].mean(),
    'Sub_ADHD': df[df['True_Class'] == 'ADHD']['Subject_Accuracy'].mean(),
    'Seg_All': df['Segment_Accuracy'].mean(),
    'Seg_Ctrl': df[df['True_Class'] == 'Control']['Segment_Accuracy'].mean(),
    'Seg_ADHD': df[df['True_Class'] == 'ADHD']['Segment_Accuracy'].mean(),
}

# 終端機顯示
print("\n" + "="*50)
print(f"📊 模式: {mode_label} 最終結果")
print("-" * 50)
print(f"Subject Accuracy (Avg): {summary['Sub_All']:.4f}")
print(f"Segment Accuracy (Avg): {summary['Seg_All']:.4f}")
print("="*50)

# 儲存 CSV 與 摘要
df.to_csv(output_folder / f"Detail_{mode_label}.csv", index=False)
with open(output_folder / "Summary.txt", "w") as f:
    f.write(f"Mode: {mode_label}\nChannels: {used_channels}\n")
    for k, v in summary.items(): f.write(f"{k}: {v:.4f}\n")

print(f"🎉 存檔成功！路徑: {output_folder}")