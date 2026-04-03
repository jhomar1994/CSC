"""Publication-quality figure generation for all CSC experiments."""

import os
import numpy as np
import matplotlib.pyplot as plt

# Use a clean academic style
plt.style.use('seaborn-v0_8-paper')
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'legend.fontsize': 10,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.dpi': 150,
    'savefig.dpi': 300,
})

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')

# Color palette
COLORS = {
    'csc': '#2196F3',       # Blue
    'fast_csc': '#D32F2F',  # Red
    'kkm': '#FF9800',       # Orange
    'sklearn': '#4CAF50',   # Green
}
MARKERS = {
    'csc': 'o',
    'fast_csc': 'D',
    'kkm': 's',
    'sklearn': '^',
}
LABELS = {
    'csc': 'CSC',
    'fast_csc': 'Fast CSC (ours)',
    'kkm': 'Coreset k-means',
    'sklearn': 'sklearn SC',
}


def _ensure_results_dir():
    os.makedirs(RESULTS_DIR, exist_ok=True)


def plot_lfr(results, save=True):
    """Generate Figure 1: LFR Benchmark results.

    Two subplots: (left) Running time vs k, (right) ARI vs k.
    """
    _ensure_results_dir()
    k_values = results['k_values']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    for method in ['csc', 'fast_csc', 'kkm', 'sklearn']:
        data = results[method]
        # Each entry in data['time'] is a list of repeats for one k value
        time_means = [np.nanmean(t) for t in data['time']]
        time_stds = [np.nanstd(t) for t in data['time']]
        ari_means = [np.nanmean(a) for a in data['ari']]
        ari_stds = [np.nanstd(a) for a in data['ari']]

        ax1.errorbar(k_values, time_means, yerr=time_stds,
                     color=COLORS[method], marker=MARKERS[method],
                     label=LABELS[method], capsize=3, linewidth=1.5,
                     markersize=6)

        ax2.errorbar(k_values, ari_means, yerr=ari_stds,
                     color=COLORS[method], marker=MARKERS[method],
                     label=LABELS[method], capsize=3, linewidth=1.5,
                     markersize=6)

    ax1.set_xlabel('Number of clusters (k)')
    ax1.set_ylabel('Running time (s)')
    ax1.set_yscale('log')
    ax1.legend()
    ax1.set_title('LFR: Running Time')
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel('Number of clusters (k)')
    ax2.set_ylabel('Adjusted Rand Index')
    ax2.legend()
    ax2.set_title('LFR: Clustering Quality')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(-0.05, 1.05)

    fig.tight_layout()

    if save:
        path = os.path.join(RESULTS_DIR, 'figure_lfr.pdf')
        fig.savefig(path, bbox_inches='tight')
        fig.savefig(path.replace('.pdf', '.png'), bbox_inches='tight')
        print(f"Saved: {path}")

    return fig


def _plot_vary_coreset(results, dataset_name, save=True):
    """Generic figure for ORL / Fashion-MNIST: vary coreset size.

    Three subplots: (left) Time vs coreset size,
                    (middle) ARI vs coreset size,
                    (right) NCut vs coreset size.
    sklearn baseline shown as horizontal line.
    """
    _ensure_results_dir()
    coreset_sizes = results['coreset_sizes']

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.5))

    for method in ['csc', 'fast_csc', 'kkm']:
        data = results[method]
        time_means = [np.nanmean(t) for t in data['time']]
        time_stds = [np.nanstd(t) for t in data['time']]
        ari_means = [np.nanmean(a) for a in data['ari']]
        ari_stds = [np.nanstd(a) for a in data['ari']]
        ncut_means = [np.nanmean(n) for n in data['ncut']]
        ncut_stds = [np.nanstd(n) for n in data['ncut']]

        ax1.errorbar(coreset_sizes, time_means, yerr=time_stds,
                     color=COLORS[method], marker=MARKERS[method],
                     label=LABELS[method], capsize=3, linewidth=1.5,
                     markersize=6)

        ax2.errorbar(coreset_sizes, ari_means, yerr=ari_stds,
                     color=COLORS[method], marker=MARKERS[method],
                     label=LABELS[method], capsize=3, linewidth=1.5,
                     markersize=6)

        ax3.errorbar(coreset_sizes, ncut_means, yerr=ncut_stds,
                     color=COLORS[method], marker=MARKERS[method],
                     label=LABELS[method], capsize=3, linewidth=1.5,
                     markersize=6)

    # sklearn baseline horizontal lines
    sk = results['sklearn']
    if sk['time'] is not None:
        ax1.axhline(y=sk['time'], color=COLORS['sklearn'], linestyle='--',
                    linewidth=1.5, label=LABELS['sklearn'])
    if sk['ari'] is not None:
        ax2.axhline(y=sk['ari'], color=COLORS['sklearn'], linestyle='--',
                    linewidth=1.5, label=LABELS['sklearn'])
    if sk['ncut'] is not None:
        ax3.axhline(y=sk['ncut'], color=COLORS['sklearn'], linestyle='--',
                    linewidth=1.5, label=LABELS['sklearn'])

    ax1.set_xlabel('Coreset size (m)')
    ax1.set_ylabel('Running time (s)')
    ax1.legend()
    ax1.set_title(f'{dataset_name}: Running Time')
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel('Coreset size (m)')
    ax2.set_ylabel('Adjusted Rand Index')
    ax2.legend()
    ax2.set_title(f'{dataset_name}: Clustering Quality')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(-0.05, 1.05)

    ax3.set_xlabel('Coreset size (m)')
    ax3.set_ylabel('Normalized Cut')
    ax3.legend()
    ax3.set_title(f'{dataset_name}: Normalized Cut')
    ax3.grid(True, alpha=0.3)

    fig.tight_layout()

    if save:
        fname = f'figure_{dataset_name.lower().replace("-", "_")}'
        path = os.path.join(RESULTS_DIR, f'{fname}.pdf')
        fig.savefig(path, bbox_inches='tight')
        fig.savefig(path.replace('.pdf', '.png'), bbox_inches='tight')
        print(f"Saved: {path}")

    return fig


def plot_orl(results, save=True):
    """Generate Figure 2: ORL Faces results."""
    return _plot_vary_coreset(results, 'ORL', save=save)


def plot_fashion_mnist(results, save=True):
    """Generate Figure 3: Fashion-MNIST results."""
    return _plot_vary_coreset(results, 'Fashion-MNIST', save=save)


def plot_all(lfr_results=None, orl_results=None, fmnist_results=None, save=True):
    """Generate all figures from experiment results."""
    figs = {}
    if lfr_results is not None:
        figs['lfr'] = plot_lfr(lfr_results, save=save)
    if orl_results is not None:
        figs['orl'] = plot_orl(orl_results, save=save)
    if fmnist_results is not None:
        figs['fmnist'] = plot_fashion_mnist(fmnist_results, save=save)
    return figs


if __name__ == '__main__':
    print("This module is meant to be imported. Run via run_all.py.")
