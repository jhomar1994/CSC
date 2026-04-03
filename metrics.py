"""Evaluation metrics: ARI, Normalized Cut, timing."""

import time
import numpy as np
from scipy import sparse
from sklearn.metrics import adjusted_rand_score


def compute_ari(true_labels, pred_labels):
    """Adjusted Rand Index."""
    return adjusted_rand_score(true_labels, pred_labels)


def compute_normalized_cut(A, labels):
    """Compute normalized cut objective: NCut = (1/k) * sum_j cut(j)/vol(j)."""
    A = sparse.csr_matrix(A, dtype=np.float64)
    unique_labels = np.unique(labels)
    k = len(unique_labels)
    degrees = np.asarray(A.sum(axis=1)).ravel()
    ncut = 0.0

    for lab in unique_labels:
        mask = labels == lab
        vol_j = degrees[mask].sum()
        if vol_j == 0:
            continue
        # Internal edges: sum of A[mask, :][:, mask]
        internal = A[mask][:, mask].sum()
        cut_j = vol_j - internal
        ncut += cut_j / vol_j

    return ncut / k


def timed_run(func, *args, **kwargs):
    """Run function and return (result, elapsed_seconds)."""
    start = time.perf_counter()
    result = func(*args, **kwargs)
    elapsed = time.perf_counter() - start
    return result, elapsed
