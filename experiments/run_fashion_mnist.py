"""Experiment: Fashion-MNIST — vary coreset size, compare CSC vs Coreset k-means vs sklearn SC."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
from config import FMNIST_CONFIG, RANDOM_SEED
from datasets.fashion_mnist import load_fashion_mnist
from csc import csc_cluster
from fast_csc import fast_csc_cluster
from coreset_kkm import coreset_kkm_cluster
from baselines import sklearn_spectral_cluster
from metrics import compute_ari, compute_normalized_cut, timed_run


def run_fmnist_experiment():
    """Run Fashion-MNIST experiment varying coreset size."""
    cfg = FMNIST_CONFIG
    k = cfg['n_clusters']
    coreset_sizes = cfg['coreset_sizes']
    n_repeats = cfg['n_repeats']
    k_nn = cfg['k_nn']
    subsample = cfg['subsample']

    print("Loading Fashion-MNIST dataset...")
    A, true_labels = load_fashion_mnist(k_nn=k_nn, subsample=subsample, seed=RANDOM_SEED)
    n = A.shape[0]
    print(f"  Graph: {n} nodes, {A.nnz // 2} edges, {k} clusters")

    results = {
        'coreset_sizes': coreset_sizes,
        'csc': {'time': [], 'ari': [], 'ncut': []},
        'fast_csc': {'time': [], 'ari': [], 'ncut': []},
        'kkm': {'time': [], 'ari': [], 'ncut': []},
        'sklearn': {'time': None, 'ari': None, 'ncut': None},
    }

    # Run sklearn spectral clustering (once — doesn't depend on coreset size)
    print("Running sklearn Spectral Clustering (this may take a while)...")
    try:
        labels_sk, t_sk = timed_run(sklearn_spectral_cluster, A, k)
        results['sklearn']['time'] = t_sk
        results['sklearn']['ari'] = compute_ari(true_labels, labels_sk)
        results['sklearn']['ncut'] = compute_normalized_cut(A, labels_sk)
        print(f"  sklearn SC: ARI={results['sklearn']['ari']:.4f}, "
              f"NCut={results['sklearn']['ncut']:.4f}, Time={t_sk:.2f}s")
    except Exception as e:
        print(f"  sklearn SC failed: {e}")

    # Run coreset methods for each coreset size
    for cs in coreset_sizes:
        print(f"\nCoreset size = {cs}")
        csc_times, csc_aris, csc_ncuts = [], [], []
        fcsc_times, fcsc_aris, fcsc_ncuts = [], [], []
        kkm_times, kkm_aris, kkm_ncuts = [], [], []

        for rep in range(n_repeats):
            rng = np.random.default_rng(RANDOM_SEED + rep)
            
            # CSC
            labels_csc, t_csc = timed_run(csc_cluster, A, k, cs, rng)
            csc_times.append(t_csc)
            csc_aris.append(compute_ari(true_labels, labels_csc))
            csc_ncuts.append(compute_normalized_cut(A, labels_csc))

            # Fast CSC
            rng2 = np.random.default_rng(RANDOM_SEED + rep)
            labels_fcsc, t_fcsc = timed_run(fast_csc_cluster, A, k, cs, rng2)
            fcsc_times.append(t_fcsc)
            fcsc_aris.append(compute_ari(true_labels, labels_fcsc))
            fcsc_ncuts.append(compute_normalized_cut(A, labels_fcsc))

            # Coreset kernel k-means
            rng3 = np.random.default_rng(RANDOM_SEED + rep)
            labels_kkm, t_kkm = timed_run(coreset_kkm_cluster, A, k, cs, rng3)
            kkm_times.append(t_kkm)
            kkm_aris.append(compute_ari(true_labels, labels_kkm))
            kkm_ncuts.append(compute_normalized_cut(A, labels_kkm))

            print(f"\r  Rep {rep + 1}/{n_repeats}... CSC ARI={csc_aris[-1]:.3f}, FCSC ARI={fcsc_aris[-1]:.3f}, KKM ARI={kkm_aris[-1]:.3f}", flush=True)

        print() # newline after reps
        results['csc']['time'].append(csc_times)
        results['csc']['ari'].append(csc_aris)
        results['csc']['ncut'].append(csc_ncuts)
        results['fast_csc']['time'].append(fcsc_times)
        results['fast_csc']['ari'].append(fcsc_aris)
        results['fast_csc']['ncut'].append(fcsc_ncuts)
        results['kkm']['time'].append(kkm_times)
        results['kkm']['ari'].append(kkm_aris)
        results['kkm']['ncut'].append(kkm_ncuts)

        print(f"  CSC:  ARI={np.mean(csc_aris):.4f}±{np.std(csc_aris):.4f}, "
              f"NCut={np.mean(csc_ncuts):.4f}, Time={np.mean(csc_times):.2f}s")
        print(f"  FCSC: ARI={np.mean(fcsc_aris):.4f}±{np.std(fcsc_aris):.4f}, "
              f"NCut={np.mean(fcsc_ncuts):.4f}, Time={np.mean(fcsc_times):.2f}s")
        print(f"  KKM:  ARI={np.mean(kkm_aris):.4f}±{np.std(kkm_aris):.4f}, "
              f"NCut={np.mean(kkm_ncuts):.4f}, Time={np.mean(kkm_times):.2f}s")

    return results


if __name__ == '__main__':
    run_fmnist_experiment()
