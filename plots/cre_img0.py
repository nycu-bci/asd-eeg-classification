import matplotlib.pyplot as plt

# 1. 定義任務名稱
tasks = ['ins/walk', 'ins/dance', 'exe/walk', 'exe/dance']

# 2. 定義模型名稱
models = ['CSP+LDA', 'Conformer', 'EEGNet', 'MBSzEEGNet', 'Oh_CNN', 'SCCNet', 'ShallowConvNet', 'SzHNN']

# 3. 數據整理
data = {
    'Auth-11ch': {
        'CSP+LDA': [0.4286, 0.4643, 0.7857, 0.7857], 'Conformer': [0.5714, 0.2857, 0.7143, 0.6429],
        'EEGNet': [0.6429, 0.3929, 0.7143, 0.7143], 'MBSzEEGNet': [0.6429, 0.4286, 0.7857, 0.7143],
        'Oh_CNN': [0.5714, 0.3214, 0.5000, 0.6429], 'SCCNet': [0.6071, 0.4286, 0.7143, 0.6429],
        'ShallowConvNet': [0.5714, 0.3572, 0.6429, 0.7143], 'SzHNN': [0.5714, 0.2858, 0.5000, 0.4286],
        'Grand Average': [0.5759, 0.3706, 0.6272, 0.6563]
    },
    'Self-11ch': {
        'CSP+LDA': [0.4286, 0.4643, 0.3571, 0.6429], 'Conformer': [0.3214, 0.6429, 0.5000, 0.7143],
        'EEGNet': [0.5000, 0.5357, 0.2857, 0.7857], 'MBSzEEGNet': [0.4643, 0.6429, 0.3572, 0.7857],
        'Oh_CNN': [0.3572, 0.5000, 0.2143, 0.7143], 'SCCNet': [0.5358, 0.5714, 0.2858, 0.7143],
        'ShallowConvNet': [0.4286, 0.7143, 0.2858, 0.7143], 'SzHNN': [0.5357, 0.6072, 0.3572, 0.7143],
        'Grand Average': [0.4464, 0.5848, 0.3661, 0.7098]
    },
    'Auth-15ch': {
        'CSP+LDA': [0.3214, 0.4286, 0.6429, 0.5000], 'Conformer': [0.6429, 0.5715, 0.7143, 0.5715],
        'EEGNet': [0.7143, 0.5357, 0.7143, 0.5714], 'MBSzEEGNet': [0.6786, 0.6072, 0.7857, 0.5000],
        'Oh_CNN': [0.5000, 0.5000, 0.5000, 0.7143], 'SCCNet': [0.6072, 0.4643, 0.7143, 0.6429],
        'ShallowConvNet': [0.5715, 0.5000, 0.6429, 0.7143], 'SzHNN': [0.5000, 0.5358, 0.5000, 0.3572],
        'Grand Average': [0.5670, 0.5179, 0.6228, 0.5446]
    },
    'Self-15ch': {
        'CSP+LDA': [0.5000, 0.5357, 0.3571, 0.7857], 'Conformer': [0.5119, 0.5358, 0.4286, 0.8572],
        'EEGNet': [0.4643, 0.6072, 0.5000, 0.7143], 'MBSzEEGNet': [0.5000, 0.5357, 0.3572, 0.7857],
        'Oh_CNN': [0.5358, 0.5357, 0.2858, 0.7857], 'SCCNet': [0.5000, 0.5357, 0.2857, 0.7857],
        'ShallowConvNet': [0.4286, 0.6072, 0.3572, 0.7143], 'SzHNN': [0.3572, 0.5357, 0.3572, 0.7143],
        'Grand Average': [0.4747, 0.5536, 0.3668, 0.7679]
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
        ax.plot(tasks, data[cond][model], label=model, color=st['color'], 
                marker=st['marker'], linestyle=st['ls'], markersize=8, alpha=0.8)
    
    st_ga = style_map['Grand Average']
    ax.plot(tasks, data[cond]['Grand Average'], label='Grand Average', 
            color=st_ga['color'], linestyle=st_ga['ls'], linewidth=st_ga['lw'])
    
    ax.set_title(f'Condition: {cond}', fontsize=16, fontweight='bold')
    ax.set_xlabel('Tasks', fontsize=12)
    ax.set_ylabel('Subject Accuracy', fontsize=12)
    ax.set_ylim(0.1, 1.0)
    ax.grid(True, linestyle='--', alpha=0.5)

# 6. 修改圖例排版與邊界 (解決截斷問題)
handles, labels = axes[0,0].get_legend_handles_labels()
# 將圖例往畫布右側放，並透過 rect 讓子圖往左靠
fig.legend(handles, labels, loc='center left', bbox_to_anchor=(0.82, 0.5), fontsize=12)

plt.suptitle('Model Performance Across Tasks and Conditions', fontsize=22, fontweight='bold', y=0.98)

# rect=[左, 下, 右, 上]，這裡右側設為 0.8 以預留空間給圖例
plt.tight_layout(rect=[0, 0.03, 0.8, 0.95])

# bbox_inches='tight' 是防截斷的最終保險
plt.savefig('result_plot.png', dpi=300, bbox_inches='tight')
# plt.show()
plt.savefig('檔案名稱.png')