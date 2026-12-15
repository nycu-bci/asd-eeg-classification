import matplotlib.pyplot as plt

# 1. 定義任務名稱
tasks = ['ins/walk', 'ins/dance', 'exe/walk', 'exe/dance']

# 2. 定義模型名稱
models = ['CSP+LDA', 'Conformer', 'EEGNet', 'MBSzEEGNet', 'Oh_CNN', 'SCCNet', 'ShallowConvNet', 'SzHNN']

# 3. 整理數據 (來自您表格中的 abs|Diff| 數值)
# 格式: [ins/walk, ins/dance, exe/walk, exe/dance]
data_abs = {
    'Auth-11ch': {
        'CSP+LDA': [0.0000, 0.3572, 0.1428, 0.1428], 'Conformer': [0.4286, 0.5714, 0.0000, 0.1429],
        'EEGNet': [0.1429, 0.0715, 0.2857, 0.0000], 'MBSzEEGNet': [0.1429, 0.1429, 0.1428, 0.2857],
        'Oh_CNN': [0.1429, 0.0714, 0.1428, 0.1429], 'SCCNet': [0.0715, 0.1429, 0.0000, 0.1429],
        'ShallowConvNet': [0.0000, 0.1429, 0.1429, 0.0000], 'SzHNN': [0.0000, 0.2857, 0.4286, 0.5714],
        'Grand Average': [0.0625, 0.2232, 0.0670, 0.1875]
    },
    'Self-11ch': {
        'CSP+LDA': [0.1429, 0.0714, 0.1429, 0.1429], 'Conformer': [0.5000, 0.2857, 0.7143, 0.2857],
        'EEGNet': [0.2858, 0.0714, 0.0000, 0.1428], 'MBSzEEGNet': [0.3572, 0.0000, 0.4285, 0.1428],
        'Oh_CNN': [0.1429, 0.0000, 0.4286, 0.0000], 'SCCNet': [0.2143, 0.0000, 0.2857, 0.0000],
        'ShallowConvNet': [0.2857, 0.0000, 0.2857, 0.2857], 'SzHNN': [0.5000, 0.2143, 0.7143, 0.2857],
        'Grand Average': [0.3036, 0.0625, 0.3570, 0.1339]
    },
    'Auth-15ch': {
        'CSP+LDA': [0.2143, 0.4286, 0.4285, 0.1428], 'Conformer': [0.1429, 0.1429, 0.0000, 0.2857],
        'EEGNet': [0.0000, 0.0714, 0.2857, 0.0000], 'MBSzEEGNet': [0.2143, 0.2143, 0.1428, 0.1428],
        'Oh_CNN': [0.1428, 0.1428, 0.1428, 0.0000], 'SCCNet': [0.2143, 0.0714, 0.0000, 0.1429],
        'ShallowConvNet': [0.2857, 0.0000, 0.1429, 0.0000], 'SzHNN': [0.1428, 0.2143, 0.4286, 0.1429],
        'Grand Average': [0.0804, 0.1607, 0.0759, 0.1250]
    },
    'Self-15ch': {
        'CSP+LDA': [0.2858, 0.2143, 0.7143, 0.1428], 'Conformer': [0.3096, 0.2143, 0.8571, 0.2857],
        'EEGNet': [0.2143, 0.0715, 0.4286, 0.2857], 'MBSzEEGNet': [0.2858, 0.0714, 0.7143, 0.4286],
        'Oh_CNN': [0.2143, 0.0714, 0.2857, 0.4286], 'SCCNet': [0.2858, 0.0714, 0.5714, 0.4286],
        'ShallowConvNet': [0.1429, 0.0715, 0.4285, 0.2857], 'SzHNN': [0.4285, 0.3572, 0.4285, 0.2857],
        'Grand Average': [0.2708, 0.0893, 0.5372, 0.3215]
    }
}

# 4. 配置視覺風格
style_map = {
    'CSP+LDA':       {'color': '#1f77b4', 'marker': 'o', 'ls': '-'},
    'Conformer':     {'color': '#ff7f0e', 'marker': 's', 'ls': '--'},
    'EEGNet':        {'color': '#2ca02c', 'marker': '^', 'ls': '-.'},
    'MBSzEEGNet':    {'color': '#d62728', 'marker': 'v', 'ls': ':'},
    'Oh_CNN':        {'color': '#9467bd', 'marker': 'D', 'ls': '-'},
    'SCCNet':        {'color': '#8c564b', 'marker': 'p', 'ls': '--'},
    'ShallowConvNet':{'color': '#e377c2', 'marker': 'h', 'ls': '-.'},
    'SzHNN':         {'color': '#7f7f7f', 'marker': '8', 'ls': ':'},
    'Grand Average': {'color': 'black',   'marker': None, 'ls': '-', 'lw': 4}
}

# 5. 開始繪圖 (2x2 佈局)
fig, axes = plt.subplots(2, 2, figsize=(18, 12), sharey=True)
conditions = ['Auth-11ch', 'Self-11ch', 'Auth-15ch', 'Self-15ch']

for i, cond in enumerate(conditions):
    ax = axes[i//2, i%2]
    for model in models:
        st = style_map[model]
        ax.plot(tasks, data_abs[cond][model], label=model, color=st['color'], 
                marker=st['marker'], linestyle=st['ls'], markersize=8, alpha=0.8)
    
    st_ga = style_map['Grand Average']
    ax.plot(tasks, data_abs[cond]['Grand Average'], label='Grand Average', 
            color=st_ga['color'], linestyle=st_ga['ls'], linewidth=st_ga['lw'])
    
    ax.set_title(f'Condition: {cond}', fontsize=16, fontweight='bold')
    ax.set_xlabel('Tasks', fontsize=12)
    ax.set_ylabel('abs|Diff| Subject Accuracy', fontsize=12)
    ax.set_ylim(-0.05, 1.0) # 為了美觀留一點底部空間
    ax.grid(True, linestyle='--', alpha=0.5)

# 6. 設置圖例與防止截斷
handles, labels = axes[0,0].get_legend_handles_labels()
fig.legend(handles, labels, loc='center left', bbox_to_anchor=(0.85, 0.5), fontsize=12)

plt.suptitle('Model Performance Disparity (abs|Diff|) Across Tasks', fontsize=22, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0.03, 0.85, 0.95])

# 儲存與顯示
plt.savefig('abs_diff_comparison.png', dpi=300, bbox_inches='tight')
plt.show()