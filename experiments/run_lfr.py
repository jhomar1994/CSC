"""Experiment: LFR Benchmark — vary number of clusters k."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
from config import LFR_CONFIG, RANDOM_SEED
from datasets.lfr import generate_lfr
from csc import csc_cluster
from fast_csc import fast_csc_cluster
from coreset_kkm import coreset_kkm_cluster
from baselines import sklearn_spectral_cluster
from metrics import compute_ari, timed_run


def run_lfr_experiment():
    """Run LFR experiment varying number of clusters."""
    cfg = LFR_CONFIG
    k_values = cfg['k_values']
    n_repeats = cfg['n_repeats']
    coreset_ratio = cfg['coreset_ratio']

    results = {
        'k_values': k_values,
        'csc': {'time': [], 'ari': []},
        'fast_csc': {'time': [], 'ari': []},
        'kkm': {'time': [], 'ari': []},
        'sklearn': {'time': [], 'ari': []},
    }

    for k in k_values:
        print(f"\n=== k = {k} clusters ===")
        n = k * cfg['n_per_cluster']
        coreset_size = max(k + 10, int(coreset_ratio * n))
        print(f"  n={n}, coreset_size={coreset_size}")

        csc_times, csc_aris = [], []
        fcsc_times, fcsc_aris = [], []
        kkm_times, kkm_aris = [], []
        sk_times, sk_aris = [], []

        for rep in range(n_repeats):
            seed = RANDOM_SEED + rep
            print(f"  Rep {rep+1}/{n_repeats}...", end="", flush=True)

            # Generate graph
            try:
                A, true_labels = generate_lfr(
                    k,
                    n_per_cluster=cfg['n_per_cluster'],
                    tau1=cfg['tau1'],
                    tau2=cfg['tau2'],
                    mu=cfg['mu'],
                    average_degree=cfg['average_degree'],
                    min_community=cfg['min_community'],
                    max_community=cfg['max_community'],
                    seed=seed,
                )
            except Exception as e:
                print(f"LFR generation failed: {e}")
                continue

            actual_k = len(np.unique(true_labels))

            # CSC
            rng = np.random.default_rng(seed)
            labels_csc, t_csc = timed_run(csc_cluster, A, actual_k, coreset_size, rng)
            csc_times.append(t_csc)
            csc_aris.append(compute_ari(true_labels, labels_csc))

            # Fast CSC
            rng3 = np.random.default_rng(seed)
            labels_fcsc, t_fcsc = timed_run(fast_csc_cluster, A, actual_k, coreset_size, rng3)
            fcsc_times.append(t_fcsc)
            fcsc_aris.append(compute_ari(true_labels, labels_fcsc))

            # Coreset kernel k-means
            rng2 = np.random.default_rng(seed)
            labels_kkm, t_kkm = timed_run(coreset_kkm_cluster, A, actual_k, coreset_size, rng2)
            kkm_times.append(t_kkm)
            kkm_aris.append(compute_ari(true_labels, labels_kkm))

            # sklearn (skip for large k to save time)
            if k <= 50:
                try:
                    labels_sk, t_sk = timed_run(sklearn_spectral_cluster, A, actual_k)
                    sk_times.append(t_sk)
                    sk_aris.append(compute_ari(true_labels, labels_sk))
                except Exception:
                    sk_times.append(np.nan)
                    sk_aris.append(np.nan)
            else:
                sk_times.append(np.nan)
                sk_aris.append(np.nan)

            print(f"\r  Rep {rep+1}/{n_repeats}... CSC ARI={csc_aris[-1]:.3f}, FCSC ARI={fcsc_aris[-1]:.3f}, KKM ARI={kkm_aris[-1]:.3f}", flush=True)

        print()

        results['csc']['time'].append(csc_times)
        results['csc']['ari'].append(csc_aris)
        results['fast_csc']['time'].append(fcsc_times)
        results['fast_csc']['ari'].append(fcsc_aris)
        results['kkm']['time'].append(kkm_times)
        results['kkm']['ari'].append(kkm_aris)
        results['sklearn']['time'].append(sk_times)
        results['sklearn']['ari'].append(sk_aris)

        print(f"  Summary: CSC ARI={np.nanmean(csc_aris):.4f}, "
              f"FCSC ARI={np.nanmean(fcsc_aris):.4f}, "
              f"KKM ARI={np.nanmean(kkm_aris):.4f}")

    return results


if __name__ == '__main__':
    run_lfr_experiment()
