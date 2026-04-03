"""Graph-to-kernel conversion: K = D^{-1} A D^{-1}, W = D, with PSD fix."""

import numpy as np
from scipy import sparse


def graph_to_kernel(A: sparse.csr_matrix):
    """Convert adjacency matrix to kernel matrix and weight matrix.

    Following the paper: K_G = D^{-1} A D^{-1}, W_G = D.
    PSD fix: add D^{-1} to diagonal so K[x,x] = 1/d_x > 0.

    Returns (K, W) both as sparse CSR matrices.
    """
    A = sparse.csr_matrix(A, dtype=np.float64)
    n = A.shape[0]

    # Degree vector
    d = np.asarray(A.sum(axis=1)).ravel()
    # Handle isolated nodes
    d[d == 0] = 1.0

    d_inv = 1.0 / d
    D_inv = sparse.diags(d_inv)

    # K = D^{-1} A D^{-1}
    K = D_inv @ A @ D_inv

    # PSD fix: add D^{-1} to diagonal => K[i,i] = 1/d_i
    K = K + D_inv

    K = sparse.csr_matrix(K)
    W = sparse.diags(d)

    return K, W


def squared_kernel_distance(K, i, j):
    """Compute Delta(phi(i), phi(j)) = K[i,i] + K[j,j] - 2*K[i,j]."""
    return K[i, i] + K[j, j] - 2.0 * K[i, j]


def squared_distances_to_set(K, x_idx, C_indices):
    """Compute min_{c in C} Delta(phi(x), phi(c)) for a single point x."""
    kxx = K[x_idx, x_idx]
    dists = []
    for c in C_indices:
        d = kxx + K[c, c] - 2.0 * K[x_idx, c]
        dists.append(max(0.0, d))
    return min(dists) if dists else kxx
