"""
plot_metrics.py -- Generate performance comparison figures for the paper
Comparison: WTC-MobResNet (this work) vs Kim & Lee 2024 (fuzzy logic baseline)
"""
import numpy as np
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
import matplotlib.pyplot as plt

FIG_DIR = 'D:/LTF/MK12/figures'

# ── Include only Internal Test (ICN+SWN+SEL) ──
results = {
    'Internal Test\n(ICN+SWN+SEL)': {
        'Ours':     {'POD': 0.9970, 'FAR': 0.0014, 'CSI': 0.9956},
        'Kim 2024': {'POD': 0.9906, 'FAR': 0.1696, 'CSI': 0.8240},
    },
}

metrics     = ['POD', 'FAR', 'CSI']
metric_full = ['POD', 'FAR', 'CSI']
higher_better = {'POD': True, 'FAR': False, 'CSI': True}

colors = {
    'Ours':     '#2196F3',
    'Kim 2024': '#FF7043',
}


# ════════════════════════════════════════
# Figure 1: grouped bar chart (3 metrics x 1 test set)
# ════════════════════════════════════════
def plot_bar_comparison():
    fig, axes = plt.subplots(1, 3, figsize=(11, 5))
    fig.suptitle('WTC-MobResNet vs Kim & Lee (2024) — Internal Test (ICN+SWN+SEL)',
                 fontsize=13, fontweight='bold', y=1.02)

    ts_key = 'Internal Test\n(ICN+SWN+SEL)'
    x = np.arange(1)
    width = 0.35

    for ax, metric, mfull in zip(axes, metrics, metric_full):
        val_ours = results[ts_key]['Ours'][metric]
        val_base = results[ts_key]['Kim 2024'][metric]

        bar1 = ax.bar(x - width/2, val_ours, width,
                      label='WTC-MobResNet (Ours)',
                      color=colors['Ours'], alpha=0.9, edgecolor='white')
        bar2 = ax.bar(x + width/2, val_base, width,
                      label='Kim & Lee (2024)',
                      color=colors['Kim 2024'], alpha=0.9, edgecolor='white')

        for bar in [bar1[0], bar2[0]]:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.005,
                    f'{h:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

        title_str = f'{mfull}\n(lower is better)' if not higher_better[metric] else mfull
        ax.set_title(title_str, fontsize=11, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(['ICN+SWN+SEL'], fontsize=9)
        ax.set_ylim(0, 1.15)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    axes[0].legend(fontsize=9, loc='upper right')
    plt.tight_layout()
    path = f'{FIG_DIR}/comparison_bar.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f'Saved: {path}')


# ════════════════════════════════════════
# Figure 2: performance summary table
# ════════════════════════════════════════
def plot_table():
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis('off')

    col_labels = ['Test Set', 'Model', 'POD↑', 'FAR↓', 'CSI↑']
    ts_key = 'Internal Test\n(ICN+SWN+SEL)'
    rows = []
    for model in ['Ours', 'Kim 2024']:
        d = results[ts_key][model]
        model_label = 'WTC-MobResNet' if model == 'Ours' else 'Kim & Lee (2024)'
        rows.append([
            'Internal (ICN+SWN+SEL)', model_label,
            f"{d['POD']:.4f}",
            f"{d['FAR']:.4f}",
            f"{d['CSI']:.4f}",
        ])

    table = ax.table(cellText=rows, colLabels=col_labels,
                     loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.5)

    for j in range(len(col_labels)):
        table[0, j].set_facecolor('#1565C0')
        table[0, j].set_text_props(color='white', fontweight='bold')

    # Highlight the Ours row (row 1)
    for j in range(len(col_labels)):
        table[1, j].set_facecolor('#E3F2FD')
    # Set the background color of the Kim row (row 2)
    for j in range(len(col_labels)):
        table[2, j].set_facecolor('#FFF3E0')

    ax.set_title('Table: Performance Comparison — Internal Test (ICN+SWN+SEL)',
                 fontsize=12, fontweight='bold', pad=20)

    path = f'{FIG_DIR}/comparison_table.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f'Saved: {path}')


# ════════════════════════════════════════
# Figure 3: radar chart
# ════════════════════════════════════════
def plot_radar():
    categories = ['POD', '1-FAR\n(Precision)', 'CSI']
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

    ts_key = 'Internal Test\n(ICN+SWN+SEL)'
    d_ours = results[ts_key]['Ours']
    d_base = results[ts_key]['Kim 2024']

    vals_ours = [d_ours['POD'], 1 - d_ours['FAR'], d_ours['CSI']] + [d_ours['POD']]
    vals_base = [d_base['POD'], 1 - d_base['FAR'], d_base['CSI']] + [d_base['POD']]

    ax.plot(angles, vals_ours, 'o-', linewidth=2,
            color=colors['Ours'], label='WTC-MobResNet (Ours)')
    ax.fill(angles, vals_ours, alpha=0.25, color=colors['Ours'])
    ax.plot(angles, vals_base, 's--', linewidth=2,
            color=colors['Kim 2024'], label='Kim & Lee (2024)')
    ax.fill(angles, vals_base, alpha=0.15, color=colors['Kim 2024'])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0.7, 1.05)
    ax.set_yticks([0.75, 0.85, 0.95, 1.0])
    ax.set_yticklabels(['0.75', '0.85', '0.95', '1.0'], fontsize=8)
    ax.set_title('Internal Test (ICN+SWN+SEL)', fontsize=12, fontweight='bold', pad=15)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.suptitle('Radar Chart: Comprehensive Performance Comparison',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = f'{FIG_DIR}/comparison_radar.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f'Saved: {path}')


if __name__ == '__main__':
    print("Generating comparison figures for the paper...")
    plot_bar_comparison()
    plot_table()
    plot_radar()
    print("\nAll figures saved to:", FIG_DIR)