"""
Analysis script for Smart FLEAT experiment results.

Reads the 4 Smart FLEAT experiment CSVs and generates:
  1. Cost comparison: SmartFLEAT vs baselines over rounds (line plot)
  2. Participation rate over rounds per scheduler (line plot)
  3. DETA-PS threshold sweep: participation rate heatmap
  4. EPGA weight entropy by energy distribution (box plot)
  5. PFTS prediction MAE vs window size (line plot)

Run from the repository root:
  python3 smart_fleat_results/Analysis\\ of\\ smart_fleat.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── Paths ────────────────────────────────────────────────────────────────────
RESULTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(RESULTS_DIR)

PIPELINE_CSV = os.path.join(REPO_ROOT, 'results_smart_fleat_full_pipeline.csv')
DETA_CSV     = os.path.join(REPO_ROOT, 'results_experiment_deta_ps.csv')
EPGA_CSV     = os.path.join(REPO_ROOT, 'results_experiment_epga.csv')
PFTS_CSV     = os.path.join(REPO_ROOT, 'results_experiment_pfts.csv')

OUTPUT_DIR = RESULTS_DIR


def load_csv(path, skip_doc=True):
    """Load CSV, skipping the docstring header lines starting with '#'."""
    if not os.path.exists(path):
        print(f'[WARN] File not found: {path}')
        return None
    comment_char = '#'
    return pd.read_csv(path, comment=comment_char)


def plot_pipeline_cost(df, out_dir):
    """Line plot: total cost per round for each scheduler."""
    if df is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, n_dev in zip(axes, sorted(df['Devices'].unique())):
        sub = df[df['Devices'] == n_dev]
        for sched in sub['Scheduler'].unique():
            s = sub[sub['Scheduler'] == sched]
            ax.plot(s['Round'], s['TotalCost'], label=sched, linewidth=1.8)
        ax.set_title(f'Total Cost per Round — {n_dev} devices')
        ax.set_xlabel('Round')
        ax.set_ylabel('Total Cost')
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(out_dir, 'smart_fleat_cost_comparison.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f'Saved: {out}')


def plot_participation_rate(df, out_dir):
    """Line plot: participation rate over rounds."""
    if df is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, n_dev in zip(axes, sorted(df['Devices'].unique())):
        sub = df[df['Devices'] == n_dev]
        for sched in sub['Scheduler'].unique():
            s = sub[sub['Scheduler'] == sched]
            ax.plot(s['Round'], s['ParticipationRate'], label=sched, linewidth=1.8)
        ax.set_title(f'Participation Rate — {n_dev} devices')
        ax.set_xlabel('Round')
        ax.set_ylabel('Participation Rate')
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(out_dir, 'smart_fleat_participation_rate.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f'Saved: {out}')


def plot_deta_threshold_heatmap(df, out_dir):
    """Heatmap: mean participation rate for each (high_thresh, low_thresh) pair."""
    if df is None:
        return
    for cost_type in df['CostType'].unique():
        sub = df[(df['CostType'] == cost_type) & (df['Devices'] == 10)]
        pivot = sub.groupby(['HighThresh', 'LowThresh'])['ParticipationRate'].mean().unstack()
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(pivot, annot=True, fmt='.2f', cmap='YlOrRd', ax=ax,
                    vmin=0, vmax=1)
        ax.set_title(f'DETA-PS Mean Participation Rate\n({cost_type} costs, 10 devices)')
        ax.set_xlabel('Low Energy Threshold')
        ax.set_ylabel('High Energy Threshold')
        plt.tight_layout()
        out = os.path.join(out_dir, f'deta_ps_heatmap_{cost_type}.png')
        plt.savefig(out, dpi=150)
        plt.close()
        print(f'Saved: {out}')


def plot_deta_cost_by_threshold(df, out_dir):
    """Box plot: total cost distribution per high_thresh value."""
    if df is None:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    sub = df[df['Devices'] == 10]
    sub = sub.copy()
    sub['ThreshPair'] = sub['HighThresh'].astype(str) + '/' + sub['LowThresh'].astype(str)
    sns.boxplot(data=sub, x='ThreshPair', y='TotalCost', hue='CostType', ax=ax)
    ax.set_title('DETA-PS: Cost Distribution by Threshold Pair (10 devices)')
    ax.set_xlabel('High/Low Threshold')
    ax.set_ylabel('Total Cost')
    plt.xticks(rotation=45)
    plt.tight_layout()
    out = os.path.join(out_dir, 'deta_ps_cost_by_threshold.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f'Saved: {out}')


def plot_epga_entropy(df, out_dir):
    """Box plot: weight entropy by aggregator and energy distribution."""
    if df is None:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=df, x='Distribution', y='WeightEntropy',
                hue='Aggregator', ax=ax)
    ax.set_title('EPGA vs Uniform: Weight Entropy by Energy Distribution')
    ax.set_xlabel('Energy Distribution')
    ax.set_ylabel('Weight Entropy (nats)')
    plt.tight_layout()
    out = os.path.join(out_dir, 'epga_weight_entropy.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f'Saved: {out}')


def plot_epga_gradient_norm(df, out_dir):
    """Line plot: gradient norm over rounds for EPGA vs Uniform."""
    if df is None:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    distributions = df['Distribution'].unique()
    for ax, dist in zip(axes, distributions):
        sub = df[(df['Distribution'] == dist) & (df['Devices'] == 10)]
        for agg in sub['Aggregator'].unique():
            s = sub[sub['Aggregator'] == agg]
            ax.plot(s['Round'], s['GradientNorm'], label=agg, linewidth=1.5)
        ax.set_title(f'Gradient Norm — {dist}')
        ax.set_xlabel('Round')
        ax.set_ylabel('||gradient||')
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(out_dir, 'epga_gradient_norm.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f'Saved: {out}')


def plot_pfts_mae(df, out_dir):
    """Line plot: prediction MAE over rounds for each window size."""
    if df is None:
        return
    pfts_df = df[df['Scheduler'] == 'PFTS']
    if pfts_df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, n_dev in zip(axes, sorted(pfts_df['Devices'].unique())):
        sub = pfts_df[pfts_df['Devices'] == n_dev]
        for window in sorted(sub['Window'].unique()):
            s = sub[sub['Window'] == window]
            ax.plot(s['Round'], s['PredictionMAE'],
                    label=f'window={window}', linewidth=1.5)
        ax.set_title(f'PFTS Prediction MAE — {n_dev} devices')
        ax.set_xlabel('Round')
        ax.set_ylabel('Prediction MAE')
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(out_dir, 'pfts_prediction_mae.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f'Saved: {out}')


def plot_pfts_cost(df, out_dir):
    """Line plot: total cost — PFTS proactive vs reactive."""
    if df is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, n_dev in zip(axes, sorted(df['Devices'].unique())):
        sub = df[df['Devices'] == n_dev]
        reactive = sub[sub['Scheduler'] == 'Reactive']
        ax.plot(reactive['Round'], reactive['TotalCost'],
                label='Reactive', linewidth=2.0, linestyle='--', color='gray')
        pfts = sub[sub['Scheduler'] == 'PFTS']
        for window in sorted(pfts['Window'].unique()):
            s = pfts[pfts['Window'] == window]
            ax.plot(s['Round'], s['TotalCost'],
                    label=f'PFTS w={window}', linewidth=1.5)
        ax.set_title(f'PFTS vs Reactive Cost — {n_dev} devices')
        ax.set_xlabel('Round')
        ax.set_ylabel('Total Cost')
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(out_dir, 'pfts_cost_comparison.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f'Saved: {out}')


def print_summary(pipeline_df, deta_df, epga_df, pfts_df):
    """Prints a statistical summary to stdout."""
    print('\n=== Smart FLEAT Experiment Summary ===\n')

    if pipeline_df is not None:
        print('--- Full Pipeline (SmartFLEAT vs Baselines) ---')
        summary = pipeline_df.groupby(['Scheduler', 'Devices'])['TotalCost'].agg(
            ['mean', 'std', 'min', 'max']
        )
        print(summary.to_string())
        print()

    if deta_df is not None:
        print('--- DETA-PS Threshold Sweep (10 devices, linear costs) ---')
        sub = deta_df[(deta_df['Devices'] == 10) & (deta_df['CostType'] == 'linear')]
        summary = sub.groupby(['HighThresh', 'LowThresh'])['ParticipationRate'].mean()
        print(summary.to_string())
        print()

    if epga_df is not None:
        print('--- EPGA Entropy (10 devices) ---')
        sub = epga_df[epga_df['Devices'] == 10]
        summary = sub.groupby(['Aggregator', 'Distribution'])['WeightEntropy'].mean()
        print(summary.to_string())
        print()

    if pfts_df is not None:
        print('--- PFTS Prediction MAE (10 devices, rounds 10+) ---')
        pfts = pfts_df[(pfts_df['Scheduler'] == 'PFTS') & (pfts_df['Devices'] == 10)
                       & (pfts_df['Round'] >= 10)]
        if not pfts.empty:
            summary = pfts.groupby('Window')['PredictionMAE'].mean()
            print(summary.to_string())
        print()


def main():
    pipeline_df = load_csv(PIPELINE_CSV)
    deta_df     = load_csv(DETA_CSV)
    epga_df     = load_csv(EPGA_CSV)
    pfts_df     = load_csv(PFTS_CSV)

    print_summary(pipeline_df, deta_df, epga_df, pfts_df)

    plot_pipeline_cost(pipeline_df, OUTPUT_DIR)
    plot_participation_rate(pipeline_df, OUTPUT_DIR)
    plot_deta_threshold_heatmap(deta_df, OUTPUT_DIR)
    plot_deta_cost_by_threshold(deta_df, OUTPUT_DIR)
    plot_epga_entropy(epga_df, OUTPUT_DIR)
    plot_epga_gradient_norm(epga_df, OUTPUT_DIR)
    plot_pfts_mae(pfts_df, OUTPUT_DIR)
    plot_pfts_cost(pfts_df, OUTPUT_DIR)

    print('\nAll plots saved to:', OUTPUT_DIR)


if __name__ == '__main__':
    main()
