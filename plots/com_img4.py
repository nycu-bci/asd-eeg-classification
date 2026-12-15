import os
import mne
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.gridspec as gridspec

# ================= 配置雙路徑 (11ch vs 15ch) =================
task = "EXE_DANCE"
roots_11ch = {
    "Author": rf"/mnt/left/home/2024/poshiang/ADHD/DeepLearning/checkpoints_results/DeepLearning_Ready/ADHD_SOFT_{task}_DEFAULT/Paper",
    "Self": rf"/mnt/left/home/2024/poshiang/ADHD/DeepLearning/checkpoints_results/DeepLearning_Ready_MyReplication/ADHD_MY_{task}_DEFAULT/Paper"
}

roots_15ch = {
    "Author": rf"/mnt/left/home/2024/poshiang/ADHD/DeepLearning/checkpoints_results/DeepLearning_Ready/ADHD_SOFT_{task}_DEFAULT/All",
    "Self": rf"/mnt/left/home/2024/poshiang/ADHD/DeepLearning/checkpoints_results/DeepLearning_Ready_MyReplication/ADHD_MY_{task}_DEFAULT/All"
}

output_combined_dir = os.path.join(roots_11ch["Self"], "Comparison_XAI_Final_Stacked_Reports")
os.makedirs(output_combined_dir, exist_ok=True)

freq_bands = ['all', 'delta', 'theta', 'alpha', 'beta', 'gamma']
montage = mne.channels.make_standard_montage('standard_1020')

# ================= 核心功能函數 =================

def get_detailed_df(root_path):
    csv_path = os.path.join(root_path, "subject_detailed_results.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return None

def get_source_assets(root_path, model_name, type_str):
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

def draw_xai_section(fig, gs_sub, assets, title_label):
    # 子區塊標題
    fig.text(0.5, gs_sub.get_position(fig).y1 + 0.005, title_label, 
             ha='center', va='bottom', fontsize=48, fontweight='bold', color='darkred')

    common_f_axis = None
    for a in assets.values():
        if a is not None and a['f_axis'] is not None:
            common_f_axis = a['f_axis']
            break
    if common_f_axis is None: common_f_axis = np.linspace(0, 40, 100)

    inner_gs = gridspec.GridSpecFromSubplotSpec(10, 12, subplot_spec=gs_sub, hspace=0.15, wspace=0.3)

    for src_idx, src_label in enumerate(["Author", "Self"]):
        col_start = src_idx * 6
        asset = assets[src_label]

        for col_idx, band in enumerate(freq_bands):
            v_min, v_max = 0, 1
            if asset is not None:
                v_vals = []
                for cls in ['Control', 'ASD']:
                    if asset['topo'][cls] is not None:
                        v_vals.extend(asset['topo'][cls][band].values)
                if len(v_vals) > 0:
                    v_min, v_max = min(v_vals), max(v_vals)
                    if v_min == v_max: v_min, v_max = v_min - 0.01, v_max + 0.01

            for row_idx, cls_name in enumerate(['Control', 'ASD']):
                ax_topo = fig.add_subplot(inner_gs[row_idx * 2 : row_idx * 2 + 2, col_start + col_idx])
                
                if row_idx == 0:
                    ax_topo.set_title(band.upper(), fontsize=24, fontweight='bold', pad=8)
                if col_idx == 0:
                    ax_topo.annotate(f"{src_label}\n{cls_name}", xy=(-0.4, 0.5), xycoords='axes fraction', 
                                     rotation=90, va='center', ha='center', fontsize=28, fontweight='bold')

                if asset is None or asset['topo'][cls_name] is None:
                    ax_topo.text(0.5, 0.5, 'No Data', ha='center', va='center', color='gray', fontsize=20)
                    ax_topo.axis('off'); continue

                topo_df = asset['topo'][cls_name]
                ch_names = topo_df['Channel'].tolist()
                pos = np.array([montage.get_positions()['ch_pos'][ch][:2] for ch in ch_names])
                
                mne.viz.plot_topomap(
                    topo_df[band].values, pos, axes=ax_topo, show=False, 
                    cmap='Reds', contours=0, sphere=(0, 0, 0, 0.09), 
                    extrapolate='box', vlim=(v_min, v_max)
                )
                for p, name in zip(pos, ch_names):
                    ax_topo.text(p[0], p[1], name, ha='center', va='center', fontsize=14, fontweight='bold')

        ax_psd = fig.add_subplot(inner_gs[5:9, col_start : col_start + 6])
        if asset is not None:
            psd_drawn = False
            for cls_name, color in zip(['ASD', 'Control'], ['#1f77b4', '#ff7f0e']):
                if asset['psd'][cls_name]:
                    avg_psd = np.mean(asset['psd'][cls_name], axis=0)
                    ax_psd.semilogy(common_f_axis, avg_psd, label=cls_name, color=color, lw=6)
                    psd_drawn = True

            if psd_drawn:
                for v_line in [4, 8, 12, 30]:
                    ax_psd.axvline(x=v_line, color='gray', linestyle='--', alpha=0.5, lw=2)
                ax_psd.set_title(f"{src_label} PSD Analysis", fontsize=32, fontweight='bold', pad=15)
                ax_psd.set_xlim([0, 40])
                ax_psd.legend(fontsize=22, loc='upper right', frameon=False)
                ax_psd.tick_params(labelsize=20)
        else:
            ax_psd.text(0.5, 0.5, 'No PSD Data', ha='center', va='center', fontsize=26)
            ax_psd.axis('off')

def generate_grand_stacked_report(model_name, is_correct_type):
    type_str = "correct" if is_correct_type else "error"
    print(f"🚀 正在合成具備總標題的對照報告: {model_name} ...")

    assets_11 = {"Author": get_source_assets(roots_11ch["Author"], model_name, type_str),
                 "Self": get_source_assets(roots_11ch["Self"], model_name, type_str)}
    assets_15 = {"Author": get_source_assets(roots_15ch["Author"], model_name, type_str),
                 "Self": get_source_assets(roots_15ch["Self"], model_name, type_str)}

    # 建立超大畫布
    fig = plt.figure(figsize=(48, 40), facecolor='white')

    # 添加全圖總標題 (Grand Title)
    fig.text(0.5, 0.98, f"Comprehensive XAI Comparison | Task: {task} | Model: {model_name} ({type_str.upper()})", 
             ha='center', va='top', fontsize=56, fontweight='bold', color='black')

    # 配置 GridSpec，為頂部總標題留出 0.92 的空間
    main_gs = gridspec.GridSpec(2, 1, height_ratios=[1, 1], hspace=0.12, top=0.92, bottom=0.04, left=0.06, right=0.94)

    draw_xai_section(fig, main_gs[0], assets_11, "--- 11-Channel Configuration (Author vs. Self) ---")
    draw_xai_section(fig, main_gs[1], assets_15, "--- 15-Channel Configuration (Author vs. Self) ---")

    save_path = os.path.join(output_combined_dir, f"{model_name}_{type_str}_{task}_Stacked_Final.png")
    plt.savefig(save_path, dpi=120, bbox_inches='tight', pad_inches=0.3)
    plt.close()
    print(f"✅ 終極報告存檔成功: {save_path}")

# ================= 執行入口 =================

base_df = get_detailed_df(roots_11ch["Self"])
if base_df is not None:
    models = base_df['Model'].unique()
    for model in models:
        # 你可以根據需求選擇跑 correct 還是 error 案例
        generate_grand_stacked_report(model, is_correct_type=True)
else:
    print(f"❌ 找不到 CSV 文件，請檢查路徑: {roots_11ch['Self']}")