"""Coreset Kernel k-means baseline (Jiang et al., 2024)."""

import numpy as np
from scipy import sparse

from kernels import graph_to_kernel
from coreset import build_coreset, _kernel_diag


def _kernel_kmeans_lloyd(K_dense, weights, k, rng, max_iter=100, n_init=5):
    """Run kernel k-means (Lloyd's algorithm) on a small dense kernel matrix.

    Returns labels of shape (m,).
    """
    m = K_dense.shape[0]
    best_labels = None
    best_cost = np.inf

    for _ in range(n_init):
        # k-means++ init in kernel space
        centers_idx = [int(rng.integers(0, m))]
        K_diag = np.diag(K_dense)

        for _ in range(k - 1):
            dists = np.full(m, np.inf)
            for c in centers_idx:
                d = K_diag + K_diag[c] - 2.0 * K_dense[:, c]
                d = np.maximum(d, 0.0)
                dists = np.minimum(dists, d)
            probs = weights * dists
            total = probs.sum()
            if total > 0:
                probs /= total
            else:
                probs = np.ones(m) / m
            new_c = int(rng.choice(m, p=probs))
            centers_idx.append(new_c)

        # Lloyd iterations
        labels = np.zeros(m, dtype=int)
        for iteration in range(max_iter):
            # Assign each point to nearest centroid
            old_labels = labels.copy()

            # Compute centroid self-similarities for each cluster
            centroid_self = np.zeros(k)
            cluster_weight_sum = np.zeros(k)
            for j in range(k):
                mask = labels == j
                if not mask.any():
                    continue
                w = weights[mask]
                ws = w.sum()
                cluster_weight_sum[j] = ws
                if ws > 0:
                    K_sub = K_dense[np.ix_(mask, mask)]
                    w_norm = w / ws  # normalized weights avoid overflow
                    centroid_self[j] = w_norm @ K_sub @ w_norm

            # Compute distances to centroids
            for i in range(m):
                best_d = np.inf
                best_j = 0
                for j in range(k):
                    ws = cluster_weight_sum[j]
                    if ws == 0:
                        d = K_diag[i]
                    else:
                        mask = labels == j
                        w = weights[mask]
                        w_norm = w / ws
                        weighted_k = (K_dense[i, mask] * w_norm).sum()
                        d = K_diag[i] - 2.0 * weighted_k + centroid_self[j]
                    if d < best_d:
                        best_d = d
                        best_j = j
                labels[i] = best_j

            # Check convergence
            if np.array_equal(labels, old_labels):
                break

            # Handle empty clusters
            for j in range(k):
                if not (labels == j).any():
                    # Reassign farthest point from largest cluster
                    largest = np.argmax([np.sum(labels == jj) for jj in range(k)])
                    mask_largest = np.where(labels == largest)[0]
                    rand_idx = mask_largest[rng.integers(0, len(mask_largest))]
                    labels[rand_idx] = j

        # Compute cost
        cost = 0.0
        for j in range(k):
            mask = labels == j
            if not mask.any():
                continue
            w = weights[mask]
            ws = w.sum()
            if ws > 0:
                K_sub = K_dense[np.ix_(mask, mask)]
                w_norm = w / ws
                centroid_self_j = w_norm @ K_sub @ w_norm
                for idx in np.where(mask)[0]:
                    w_norm_j = weights[mask] / ws
                    weighted_k = (K_dense[idx, mask] * w_norm_j).sum()
                    cost += weights[idx] * (K_diag[idx] - 2.0 * weighted_k + centroid_self_j)

        if cost < best_cost:
            best_cost = cost
            best_labels = labels.copy()

    return best_labels


def coreset_kkm_cluster(A, k, coreset_size, rng):
    """Coreset Kernel k-means clustering.

    Same coreset construction as CSC, but uses Lloyd's kernel k-means
    on the coreset instead of spectral clustering.
    """
    # Step 1: Convert graph to kernel
    K, W = graph_to_kernel(A)

    # Step 2: Build coreset
    coreset_indices, coreset_weights = build_coreset(K, W, k, coreset_size, rng)

    # Step 3: Run kernel k-means on coreset
    K_sub = K[np.ix_(coreset_indices, coreset_indices)]
    if sparse.issparse(K_sub):
        K_sub = K_sub.toarray()

    m = len(coreset_indices)
    actual_k = min(k, m)

    if m <= actual_k:
        coreset_labels = np.arange(m) % actual_k
    else:
        coreset_labels = _kernel_kmeans_lloyd(K_sub, coreset_weights, actual_k, rng)

    # Step 4: Label all nodes via nearest coreset centroid
    n = K.shape[0]
    K_diag = _kernel_diag(K)

    # Precompute per-cluster
    cluster_members = {}
    cluster_weight_sum = np.zeros(actual_k)
    centroid_self = np.zeros(actual_k)

    for lab in range(actual_k):
        mask = coreset_labels == lab
        members = coreset_indices[mask]
        weights = coreset_weights[mask]
        cluster_members[lab] = (members, weights)
        w_sum = weights.sum()
        cluster_weight_sum[lab] = w_sum
        if w_sum > 0:
            Ks = K_sub[np.ix_(mask, mask)]
            w_norm = weights / w_sum  # normalized to avoid overflow
            centroid_self[lab] = w_norm @ Ks @ w_norm

    # Assign each point
    K_to_coreset = K[:, coreset_indices]
    if sparse.issparse(K_to_coreset):
        K_to_coreset = K_to_coreset.toarray()

    labels = np.zeros(n, dtype=int)
    dist_all = np.full(n, np.inf)

    for lab in range(actual_k):
        mask = coreset_labels == lab
        weights = coreset_weights[mask]
        w_sum = cluster_weight_sum[lab]
        if w_sum == 0:
            continue
        w_norm = weights / w_sum
        weighted_sum = K_to_coreset[:, mask] @ w_norm
        d = K_diag - 2.0 * weighted_sum + centroid_self[lab]
        d = np.nan_to_num(d, nan=np.inf, posinf=np.inf)
        d = np.maximum(d, 0.0)
        better = d < dist_all
        labels[better] = lab
        dist_all = np.minimum(dist_all, d)

    return labels
