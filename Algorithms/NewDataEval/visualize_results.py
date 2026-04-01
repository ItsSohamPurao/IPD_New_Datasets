"""
visualize_results.py

Generates publication-quality comparison charts for all feature selection
algorithms across 3 datasets.

Charts produced:
  - Per-metric vertical bar charts (Accuracy, Macro F1, Weighted F1, Macro Precision, Macro Recall)
  - Feature count comparison
  - Grouped comparison across all datasets

Saves all graphs to: Results/Graphs/
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ========================================
# CONFIGURATION
# ========================================
RESULTS_DIR = r'D:\ACTUAL_STUDY_MATERIAL\IPD_NEW_DATA\Results'
GRAPHS_DIR = os.path.join(RESULTS_DIR, 'Graphs')
os.makedirs(GRAPHS_DIR, exist_ok=True)

DATASETS = ['Malware', 'TUANDROMD', 'Dropout']

METRICS = [
    ('accuracy',           'Accuracy',           '{:.4f}'),
    ('macro_f1',           'Macro F1-Score',      '{:.4f}'),
    ('weighted_f1',        'Weighted F1-Score',   '{:.4f}'),
    ('macro_precision',    'Macro Precision',     '{:.4f}'),
    ('macro_recall',       'Macro Recall',        '{:.4f}'),
]

sns.set_theme(style='whitegrid', font_scale=1.1)
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['font.family'] = 'sans-serif'


# ========================================
# LOAD & MERGE DATA
# ========================================
def load_all_results():
    frames = []
    for ds in DATASETS:
        csv_path = os.path.join(RESULTS_DIR, ds, 'study_results.csv')
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            df = df.drop_duplicates(subset=['algorithm'], keep='last')
            frames.append(df)
            print(f"  Loaded {ds}: {len(df)} algorithms")
        else:
            print(f"  WARNING: {csv_path} not found!")
    combined = pd.concat(frames, ignore_index=True)
    print(f"\nTotal records: {len(combined)}")
    return combined


# ========================================
# CHART 1: PER-METRIC VERTICAL BAR CHARTS
# ========================================
def plot_metric_per_dataset(df, metric_col, metric_name, fmt_str):
    for ds in DATASETS:
        ds_df = df[df['dataset'] == ds].copy()
        if ds_df.empty:
            continue

        # Sort ascending so best is on the right
        ds_df = ds_df.sort_values(metric_col, ascending=True)

        n_algos = len(ds_df)
        fig_width = max(10, n_algos * 0.75 + 2)
        fig, ax = plt.subplots(figsize=(fig_width, 7))

        # Each bar gets a distinct solid color from the viridis gradient
        colors = [plt.cm.viridis(i / max(n_algos - 1, 1)) for i in range(n_algos)]

        bars = ax.bar(
            range(n_algos),
            ds_df[metric_col].values,
            color=colors,
            edgecolor='white',
            linewidth=0.8,
            width=0.7
        )

        # Value labels on top of each bar
        for bar, val in zip(bars, ds_df[metric_col].values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + ds_df[metric_col].max() * 0.008,
                fmt_str.format(val),
                ha='center', va='bottom',
                fontsize=9, fontweight='bold', color='#333333'
            )

        ax.set_xticks(range(n_algos))
        ax.set_xticklabels(ds_df['algorithm'].values, rotation=45, ha='right', fontsize=10)
        ax.set_ylabel(metric_name, fontsize=13, fontweight='bold')
        ax.set_xlabel('Feature Selection Algorithm', fontsize=13, fontweight='bold')
        ax.set_title(
            f'Comparison of Feature Selection Algorithm Performance by {metric_name}\n{ds} Dataset',
            fontsize=14, fontweight='bold', pad=15
        )

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        y_max = ds_df[metric_col].max()
        y_min = ds_df[metric_col].min()
        ax.set_ylim(0, y_max * 1.08)

        plt.tight_layout()
        filename = f'{metric_col}_{ds}.png'
        plt.savefig(os.path.join(GRAPHS_DIR, filename), bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  ✓ {filename}")


# ========================================
# CHART 2: FEATURE COUNT COMPARISON (VERTICAL)
# ========================================
def plot_feature_counts(df):
    for ds in DATASETS:
        ds_df = df[df['dataset'] == ds].copy()
        if ds_df.empty:
            continue

        ds_df = ds_df.sort_values('features_selected', ascending=True)
        total_features = ds_df['total_features'].iloc[0]

        n_algos = len(ds_df)
        fig_width = max(10, n_algos * 0.75 + 2)
        fig, ax = plt.subplots(figsize=(fig_width, 7))

        colors = [plt.cm.viridis(i / max(n_algos - 1, 1)) for i in range(n_algos)]

        bars = ax.bar(
            range(n_algos),
            ds_df['features_selected'].values,
            color=colors,
            edgecolor='white',
            linewidth=0.8,
            width=0.7
        )

        for bar, val in zip(bars, ds_df['features_selected'].values):
            pct = val / total_features * 100
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + total_features * 0.01,
                f'{int(val)}\n({pct:.0f}%)',
                ha='center', va='bottom',
                fontsize=9, fontweight='bold', color='#333333'
            )

        # Reference line at total features
        ax.axhline(y=total_features, color='#e74c3c', linestyle='--',
                   linewidth=1.5, alpha=0.7, label=f'Total features ({int(total_features)})')
        ax.legend(fontsize=11, loc='upper left')

        ax.set_xticks(range(n_algos))
        ax.set_xticklabels(ds_df['algorithm'].values, rotation=45, ha='right', fontsize=10)
        ax.set_ylabel('Number of Features Selected', fontsize=13, fontweight='bold')
        ax.set_xlabel('Feature Selection Algorithm', fontsize=13, fontweight='bold')
        ax.set_title(
            f'Features Selected by Each Algorithm — {ds} Dataset',
            fontsize=14, fontweight='bold', pad=15
        )

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_ylim(0, total_features * 1.18)

        plt.tight_layout()
        filename = f'features_selected_{ds}.png'
        plt.savefig(os.path.join(GRAPHS_DIR, filename), bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  ✓ {filename}")


# ========================================
# CHART 3: GROUPED BAR (all datasets side by side)
# ========================================
def plot_grouped_comparison(df):
    for metric_col, metric_name, fmt_str in METRICS:
        pivot = df.pivot_table(
            index='algorithm', columns='dataset',
            values=metric_col, aggfunc='last'
        )
        pivot = pivot[[c for c in DATASETS if c in pivot.columns]]
        pivot['_mean'] = pivot.mean(axis=1)
        pivot = pivot.sort_values('_mean', ascending=False)
        pivot = pivot.drop(columns=['_mean'])

        n_algos = len(pivot)
        fig, ax = plt.subplots(figsize=(max(14, n_algos * 1.2), 7))

        x = np.arange(n_algos)
        width = 0.25
        dataset_colors = ['#2ecc71', '#3498db', '#e74c3c']

        for i, ds in enumerate(pivot.columns):
            vals = pivot[ds].values
            offset = (i - 1) * width
            bars = ax.bar(
                x + offset, vals, width,
                label=ds, color=dataset_colors[i],
                edgecolor='white', linewidth=0.5, alpha=0.85
            )
            for bar, val in zip(bars, vals):
                if not np.isnan(val):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.003,
                        fmt_str.format(val),
                        ha='center', va='bottom',
                        fontsize=7, fontweight='bold', rotation=45
                    )

        ax.set_xlabel('Feature Selection Algorithm', fontsize=13, fontweight='bold')
        ax.set_ylabel(metric_name, fontsize=13, fontweight='bold')
        ax.set_title(
            f'{metric_name} — All Datasets Comparison',
            fontsize=15, fontweight='bold', pad=15
        )
        ax.set_xticks(x)
        ax.set_xticklabels(pivot.index, rotation=40, ha='right', fontsize=10)
        ax.legend(fontsize=11, title='Dataset', title_fontsize=12)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        y_min = pivot.min().min()
        y_max = pivot.max().max()
        y_range = y_max - y_min
        ax.set_ylim(max(0, y_min - y_range * 0.1), y_max + y_range * 0.15)

        plt.tight_layout()
        filename = f'grouped_{metric_col}_all_datasets.png'
        plt.savefig(os.path.join(GRAPHS_DIR, filename), bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  ✓ {filename}")


# ========================================
# CHART 4: FEATURE COUNT GROUPED
# ========================================
def plot_feature_counts_grouped(df):
    pivot = df.pivot_table(
        index='algorithm', columns='dataset',
        values='features_selected', aggfunc='last'
    )
    pivot = pivot[[c for c in DATASETS if c in pivot.columns]]
    pivot['_mean'] = pivot.mean(axis=1)
    pivot = pivot.sort_values('_mean', ascending=False)
    pivot = pivot.drop(columns=['_mean'])

    n_algos = len(pivot)
    fig, ax = plt.subplots(figsize=(max(14, n_algos * 1.2), 7))

    x = np.arange(n_algos)
    width = 0.25
    dataset_colors = ['#2ecc71', '#3498db', '#e74c3c']

    for i, ds in enumerate(pivot.columns):
        vals = pivot[ds].values
        offset = (i - 1) * width
        bars = ax.bar(
            x + offset, vals, width,
            label=ds, color=dataset_colors[i],
            edgecolor='white', linewidth=0.5, alpha=0.85
        )
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.5,
                    str(int(val)),
                    ha='center', va='bottom',
                    fontsize=8, fontweight='bold'
                )

    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=40, ha='right', fontsize=10)
    ax.set_xlabel('Feature Selection Algorithm', fontsize=13, fontweight='bold')
    ax.set_ylabel('Number of Features Selected', fontsize=13, fontweight='bold')
    ax.set_title(
        'Features Selected — All Datasets Comparison',
        fontsize=15, fontweight='bold', pad=15
    )
    ax.legend(fontsize=11, title='Dataset', title_fontsize=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    filepath = os.path.join(GRAPHS_DIR, 'grouped_features_selected_all_datasets.png')
    plt.savefig(filepath, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✓ grouped_features_selected_all_datasets.png")


# ========================================
# MAIN
# ========================================
if __name__ == '__main__':
    print("=" * 70)
    print("GENERATING VISUALIZATIONS")
    print("=" * 70)

    print("\nLoading results...")
    df = load_all_results()

    print("\n--- Per-Dataset Metric Charts ---")
    for metric_col, metric_name, fmt_str in METRICS:
        print(f"\n  Metric: {metric_name}")
        plot_metric_per_dataset(df, metric_col, metric_name, fmt_str)

    print("\n--- Feature Count Charts ---")
    plot_feature_counts(df)

    print("\n--- Grouped Comparison Charts ---")
    plot_grouped_comparison(df)
    plot_feature_counts_grouped(df)

    n_files = len([f for f in os.listdir(GRAPHS_DIR) if f.endswith('.png')])
    print(f"\n{'=' * 70}")
    print(f"DONE — {n_files} graphs saved to: {GRAPHS_DIR}")
    print(f"{'=' * 70}")
