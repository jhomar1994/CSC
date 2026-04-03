"""Fashion-MNIST dataset -> k-NN graph."""

import os
import numpy as np
from scipy import sparse
from sklearn.datasets import fetch_openml
from sklearn.neighbors import kneighbors_graph


CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')


def load_fashion_mnist(k_nn=50, subsample=20000, seed=42):
    """Load Fashion-MNIST, optionally subsample, and build k-NN graph.

    Returns (A, labels) where A is a sparse symmetric adjacency matrix.
    """
    cache_path = os.path.join(CACHE_DIR, f'fmnist_{k_nn}nn_sub{subsample}.npz')
    labels_cache = os.path.join(CACHE_DIR, f'fmnist_labels_sub{subsample}.npy')

    if os.path.exists(cache_path) and os.path.exists(labels_cache):
        A = sparse.load_npz(cache_path)
        labels = np.load(labels_cache)
        return A, labels

    print("Downloading Fashion-MNIST (first time only)...")
    data = fetch_openml('Fashion-MNIST', version=1, as_frame=False, parser='liac-arff')
    X = data.data.astype(np.float64)
    y = data.target.astype(int)

    # Normalize
    X = X / 255.0

    # Subsample for feasibility
    if subsample and subsample < len(X):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), size=subsample, replace=False)
        X = X[idx]
        y = y[idx]

    print(f"Building {k_nn}-NN graph on {len(X)} points...")
    A = kneighbors_graph(X, n_neighbors=k_nn, mode='connectivity', include_self=False)

    # Symmetrize
    A = A + A.T
    A = (A > 0).astype(np.float64)
    A = sparse.csr_matrix(A)

    # Cache
    os.makedirs(CACHE_DIR, exist_ok=True)
    sparse.save_npz(cache_path, A)
    np.save(labels_cache, y)

    return A, y
