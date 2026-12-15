import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# 整理 Subject-level BA 數據
data = {
    'Paradigm': ['Fixation']*8 + ['Instruction']*8 + ['Execution']*8,
    'Task': ['Walk', 'Walk', 'Walk', 'Walk', 'Dance', 'Dance', 'Dance', 'Dance'] * 3,
    'Rate': [0, 12.5, 25, 50] * 6,
    'BA': [100.0, 60.7, 57.2, 42.9, 92.9, 85.7, 57.1, 46.5,  # Fixation
           100.0, 57.2, 50.0, 50.0, 89.3, 85.7, 57.2, 53.6,  # Instruction
           92.9, 50.0, 50.0, 50.0, 85.7, 64.3, 64.3, 42.9]   # Execution
}
df = pd.DataFrame(data)

# 繪圖設定
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
paradigms = ['Fixation', 'Instruction', 'Execution']

for i, para in enumerate(paradigms):
    sns.lineplot(data=df[df['Paradigm'] == para], x='Rate', y='BA', hue='Task', 
                 marker='o', ax=axes[i], linewidth=2.5, markersize=8)
    axes[i].set_title(f'{para} Paradigm', fontsize=14, fontweight='bold')
    axes[i].set_xlabel('Label Permutation Rate (%)', fontsize=12)
    axes[i].set_ylabel('Balanced Accuracy (%)', fontsize=12)
    axes[i].set_ylim(30, 105)

plt.tight_layout()
# 設定儲存路徑與格式
output_path = '/mnt/home/2024/poshiang/ADHD/DeepLearning/plots/performance_decay_curve.pdf'
plt.savefig(output_path, dpi=300, bbox_inches='tight')

# 如果你需要同時保留顯示圖表，請保留 show()
plt.show()

print(f"圖表已成功儲存至: {output_path}")