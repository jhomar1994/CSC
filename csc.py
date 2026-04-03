"""Coreset Spectral Clustering (Algorithm 3 from the paper)."""

import numpy as np
from scipy import sparse
from sklearn.cluster import SpectralClustering

from kernels import graph_to_kernel
from coreset import build_coreset, _kernel_diag


def _assign_labels_from_coreset(K, W, coreset_indices, coreset_weights,
                                 coreset_labels, k):
    """Assign every node to the closest coreset centroid in kernel space.

    For each cluster j, the centroid is:
        c_j = sum_{i in cluster_j} w_H[i] * phi(V'[i]) / sum_{i in cluster_j} w_H[i]

    Distance from x to c_j:
        Delta(x, c_j) = K[x,x] - 2 * (sum_{i in j} w_H[i]*K[x,V'[i]]) / W_j
                         + (sum_{i,l in j} w_H[i]*w_H[l]*K[V'[i],V'[l]]) / W_j^2
    """
    n = K.shape[0]
    K_diag = _kernel_diag(K)
    unique_labels = np.arange(k)

    # Precompute per-cluster: weight sums and centroid self-similarity
    cluster_members = {}
    cluster_weight_sum = np.zeros(k)
    centroid_self = np.zeros(k)

    for lab in unique_labels:
        mask = coreset_labels == lab
        members = coreset_indices[mask]
        weights = coreset_weights[mask]
        cluster_members[lab] = (members, weights)
        w_sum = weights.sum()
        cluster_weight_sum[lab] = w_sum

        if w_sum > 0:
            # centroid self-similarity with normalized weights to avoid overflow
            K_sub = K[np.ix_(members, members)]
            if sparse.issparse(K_sub):
                K_sub = K_sub.toarray()
            w_norm = weights / w_sum
            centroid_self[lab] = w_norm @ K_sub @ w_norm

    # Assign each point to nearest centroid using argmin over distances
    # Initialize all distances to +inf
    dist_all = np.full(n, np.inf)
    labels = np.zeros(n, dtype=int)

    # Precompute dense K[all_points, coreset_indices]
    K_to_coreset = K[:, coreset_indices]
    if sparse.issparse(K_to_coreset):
        K_to_coreset = K_to_coreset.toarray()

    for lab in unique_labels:
        members, weights = cluster_members[lab]
        w_sum = cluster_weight_sum[lab]
        if w_sum == 0:
            continue
        mask = coreset_labels == lab
        w_norm = weights / w_sum
        # Weighted sum of K[x, members] for each x — shape (n,)
        weighted_sum = K_to_coreset[:, mask] @ w_norm
        # Distance to centroid j for each x
        d = K_diag - 2.0 * weighted_sum + centroid_self[lab]
        # Guard against NaN/Inf from overflow; treat as very large distance
        d = np.nan_to_num(d, nan=np.inf, posinf=np.inf)
        d = np.maximum(d, 0.0)

        better = d < dist_all
        labels[better] = lab
        dist_all = np.minimum(dist_all, d)

    return labels


def csc_cluster(A, k, coreset_size, rng, return_coreset_info=False):
    """Coreset Spectral Clustering.

    Args:
        A: sparse adjacency matrix
        k: number of clusters
        coreset_size: number of coreset points to sample
        rng: numpy random generator
        return_coreset_info: if True, also return coreset details

    Returns:
        labels: array of shape (n,) with cluster assignments
    """
    # Step 1: Convert graph to kernel
    K, W = graph_to_kernel(A)

    # Step 2: Build coreset
    coreset_indices, coreset_weights = build_coreset(K, W, k, coreset_size, rng)

    # Step 3: Build coreset affinity matrix
    # Use sqrt(w) normalization: A_H[i,j] = sqrt(w_i) * K[i,j] * sqrt(w_j)
    # This avoids overflow from large weight products (w_i*w_j) while
    # preserving the spectral structure needed for clustering.
    K_sub = K[np.ix_(coreset_indices, coreset_indices)]
    if sparse.issparse(K_sub):
        K_sub = K_sub.toarray()

    sqrt_w = np.sqrt(coreset_weights)
    A_H = sqrt_w[:, None] * K_sub * sqrt_w[None, :]

    # Make symmetric, non-negative, zero diagonal
    A_H = (A_H + A_H.T) / 2.0
    A_H = np.nan_to_num(A_H, nan=0.0, posinf=0.0, neginf=0.0)
    A_H = np.maximum(A_H, 0.0)
    np.fill_diagonal(A_H, 0.0)
    # Normalize to [0, 1] for numerical stability in eigensolver
    max_val = A_H.max()
    if max_val > 0:
        A_H = A_H / max_val


    # Step 4: Spectral clustering on coreset graph
    m = len(coreset_indices)
    actual_k = min(k, m)

    if m <= actual_k + 1:
        # Too few coreset points for spectral clustering; fall back
        coreset_labels = np.arange(m) % actual_k
    else:
        sc = SpectralClustering(
            n_clusters=actual_k,
            affinity='precomputed',
            assign_labels='kmeans',
            random_state=int(rng.integers(0, 2**31)),
            n_init=10,
        )
        sc.fit(A_H)
        coreset_labels = sc.labels_

    # Step 5: Label all nodes via nearest coreset centroid
    labels = _assign_labels_from_coreset(
        K, W, coreset_indices, coreset_weights, coreset_labels, actual_k
    )

    if return_coreset_info:
        return labels, coreset_indices, coreset_weights, coreset_labels
    return labels
