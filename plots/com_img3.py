import os
import mne
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ================= 配置雙路徑 =================
task = "EXE_DANCE"
c = "w_o_Fp"
# roots = {
#     "Auto1": rf"/mnt/left/home/2024/poshiang/ADHD/DeepLearning/checkpoints_results/T3_soft_C101_E1111/ASD_SOFT_{task}_DEFAULT/m_global_a0.2/{c}",
#     "Auto2": rf"/mnt/left/home/2024/poshiang/ADHD/DeepLearning/checkpoints_results/T3_soft_C111_E1111/ASD_SOFT_{task}_DEFAULT/m_global_a0.2/{c}"
# }

roots = {
    "Auto1": rf"/mnt/left/home/2024/poshiang/ADHD/DeepLearning/checkpoints_results/T3_soft_C101_E1111/ASD_SOFT_{task}_DEFAULT/NoAug/{c}",
    "Auto2": rf"/mnt/left/home/2024/poshiang/ADHD/DeepLearning/checkpoints_results/T3_soft_C111_E1111/ASD_SOFT_{task}_DEFAULT/NoAug/{c}"
}

output_combined_dir = os.path.join(roots["Auto1"], "Comparison_XAI_Reports")
os.makedirs(output_combined_dir, exist_ok=True)

def get_detailed_df(root_path):
    csv_path = os.path.join(root_path, "subject_detailed_results.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return None

# 以 Self 為基準獲取模型清單
base_df_path = os.path.join(roots["Auto1"], "subject_detailed_results.csv")
if os.path.exists(base_df_path):
    base_df = pd.read_csv(base_df_path)
    models = base_df['Model'].unique()
else:
    print(f"❌ 找不到基準 CSV: {base_df_path}")
    exit()

freq_bands = ['all', 'delta', 'theta', 'alpha', 'beta', 'gamma']
montage = mne.channels.make_standard_montage('standard_1020')

def get_source_assets(root_path, model_name, type_str):
    """
    獨立運算單一來源的 XAI 資產
    """
    df_current = get_detailed_df(root_path)
    if df_current is None: return None

    is_correct = (type_str == "correct")
    model_df = df_current[(df_current['Model'] == model_name) & (df_current['Correct'] == is_correct)]
    if model_df.empty: return None

    psd_data = {'Control': [], 'ASD': []}
    topo_data = {'Control': None, 'ASD': None}
    f_axis = None
    
    for _, row in model_df.iterrows():
        sub_id = row['Subject']
        cls_name = 'Control' if sub_id.lower().startswith('s') else 'ASD'
        sub_xai_dir = os.path.join(root_path, sub_id, "xai")
        topo_csv = os.path.join(sub_xai_dir, f"{model_name}_{type_str}_topo_values.csv")
        psd_csv = os.path.join(sub_xai_dir, f"{model_name}_{type_str}_psd_data.csv")

        if os.path.exists(topo_csv) and os.path.exists(psd_csv):
            df_p = pd.read_csv(psd_csv)
            f_axis = df_p['Frequency_Hz'].values
            val_col = [c for c in df_p.columns if 'PSD' in c][0]
            v_raw = df_p[val_col].values
            if v_raw.max() - v_raw.min() != 0:
                norm_val = (v_raw - v_raw.min()) / (v_raw.max() - v_raw.min())
                psd_data[cls_name].append(norm_val)
            
            t_df = pd.read_csv(topo_csv)
            if topo_data[cls_name] is None:
                topo_data[cls_name] = t_df.copy()
            else:
                topo_data[cls_name][freq_bands] += t_df[freq_bands]

    has_valid = False
    for cls in ['Control', 'ASD']:
        if topo_data[cls] is not None:
            group_count = len(psd_data[cls])
            if group_count > 0:
                topo_data[cls][freq_bands] /= group_count
                has_valid = True
    
    return {"psd": psd_data, "topo": topo_data, "f_axis": f_axis} if has_valid else None

def generate_comparison_report(model_name, is_correct_type):
    type_str = "correct" if is_correct_type else "error"
    print(f"🚀 正在強制生成對比報告: {model_name} ({type_str.upper()}) ...")

    # 1. 各自蒐集
    assets = {
        "Auto1": get_source_assets(roots["Auto1"], model_name, type_str),
        "Auto2": get_source_assets(roots["Auto2"], model_name, type_str)
    }

    # 強制開啟畫布，即使 assets 都是 None 也會生出一張寫著 No Data 的圖
    fig = plt.figure(figsize=(52, 20), facecolor='white')
    plt.suptitle(f"XAI Comparison: {model_name} ({type_str.capitalize()} Cases)", fontsize=36, fontweight='bold', y=0.98)

    # 找尋可用的頻率軸
    common_f_axis = None
    for a in assets.values():
        if a is not None and a['f_axis'] is not None:
            common_f_axis = a['f_axis']
            break
    if common_f_axis is None:
        common_f_axis = np.linspace(0, 40, 100) # 預設軸防止報錯

    # 2. 左右並列繪圖邏輯
    for src_idx, src_label in enumerate(["Auto1", "Auto2"]):
        col_start = src_idx * 6
        asset = assets[src_label]

        # --- Topomaps ---
        for col_idx, band in enumerate(freq_bands):
            # 取得該側量尺
            v_min, v_max = 0, 1
            if asset is not None:
                v_vals = []
                for cls in ['Control', 'ASD']:
                    if asset['topo'][cls] is not None:
                        v_vals.extend(asset['topo'][cls][band].values)
                if len(v_vals) > 0:
                    v_min, v_max = min(v_vals), max(v_vals)
                    if v_min == v_max: v_min, v_max = v_min - 0.01, v_max + 0.01

            last_im = None
            for row_idx, cls_name in enumerate(['Control', 'ASD']):
                ax_topo = plt.subplot2grid((10, 12), (row_idx * 2, col_start + col_idx), rowspan=2)
                
                # 不管有沒有資料，標題和側標都要畫出來維持結構
                if row_idx == 0:
                    ax_topo.set_title(band.upper(), fontsize=20, fontweight='bold', pad=10)
                if col_idx == 0:
                    ax_topo.annotate(f"{src_label}\n{cls_name}", xy=(-0.3, 0.5), xycoords='axes fraction', 
                                     rotation=90, va='center', ha='center', fontsize=24, fontweight='bold')

                if asset is None or asset['topo'][cls_name] is None:
                    ax_topo.text(0.5, 0.5, 'No Data', ha='center', va='center', fontsize=14, color='gray')
                    ax_topo.set_xticks([]); ax_topo.set_yticks([])
                    for spine in ax_topo.spines.values(): spine.set_visible(False)
                    continue

                # 繪製 Topomap
                topo_df = asset['topo'][cls_name]
                ch_names = topo_df['Channel'].tolist()
                pos = np.array([montage.get_positions()['ch_pos'][ch][:2] for ch in ch_names])
                
                im, _ = mne.viz.plot_topomap(
                    topo_df[band].values, pos, axes=ax_topo, show=False, 
                    cmap='Reds', contours=0, sphere=(0, 0, 0, 0.09), 
                    extrapolate='box', vlim=(v_min, v_max)
                )
                last_im = im

                for p, name in zip(pos, ch_names):
                    ax_topo.text(p[0], p[1], name, ha='center', va='center', fontsize=12, fontweight='bold')
                
            # Colorbar
            if last_im is not None:
                pos_topo = ax_topo.get_position()
                cbar_ax = fig.add_axes([pos_topo.x0, pos_topo.y0 - 0.015, pos_topo.width, 0.01])
                plt.colorbar(last_im, cax=cbar_ax, orientation='horizontal').ax.tick_params(labelsize=10)

        # --- PSD ---
        ax_psd = plt.subplot2grid((10, 12), (5, col_start), rowspan=4, colspan=6)
        if asset is not None:
            psd_drawn = False
            for cls_name, color in zip(['ASD', 'Control'], ['#1f77b4', '#ff7f0e']):
                if asset['psd'][cls_name]:
                    avg_psd = np.mean(asset['psd'][cls_name], axis=0)
                    ax_psd.semilogy(common_f_axis, avg_psd, label=cls_name, color=color, lw=5)
                    psd_drawn = True

            if psd_drawn:
                for v_line in [4, 8, 12, 30]:
                    ax_psd.axvline(x=v_line, color=(0.5, 0.5, 0.5), linestyle='--', linewidth=2, alpha=0.8)
                ax_psd.set_title(f"{src_label} Saliency PSD", fontsize=30, pad=25, fontweight='bold')
                ax_psd.set_xlabel("Hz", fontsize=26); ax_psd.set_ylabel("Norm PSD", fontsize=26)
                ax_psd.set_xlim([0, 40]); ax_psd.legend(fontsize=18, loc='upper right')
                ax_psd.tick_params(axis='both', which='major', labelsize=20)
        else:
            ax_psd.text(0.5, 0.5, f'No PSD Data ({src_label})', ha='center', va='center', fontsize=20, color='gray')
            ax_psd.axis('off')

    plt.subplots_adjust(hspace=0.05, wspace=0.6) 
    save_path = os.path.join(output_combined_dir, f"{model_name}_{type_str}_Classic_Compare.png")
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✅ 完成報告存檔: {save_path}")

# --- 執行 ---
for model in models:
    generate_comparison_report(model, is_correct_type=True)
    generate_comparison_report(model, is_correct_type=False)