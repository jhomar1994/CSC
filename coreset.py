"""Coreset construction: D2-sampling + importance sampling (Jiang et al., 2024)."""

import numpy as np
from scipy import sparse


def _kernel_diag(K, indices=None):
    """Extract diagonal of K for given indices (or all)."""
    if indices is None:
        if sparse.issparse(K):
            return np.asarray(K.diagonal()).ravel()
        return np.diag(K)
    if sparse.issparse(K):
        return np.array([K[i, i] for i in indices])
    return K[indices, indices]


def _batch_distances_to_centers(K, K_diag, center_indices, W_diag=None):
    """Compute min distance from each point to the nearest center.

    Delta(phi(x), phi(c)) = K[x,x] + K[c,c] - 2*K[x,c]
    Returns array of shape (n,).
    """
    n = K.shape[0]
    dist = np.full(n, np.inf)
    c_diags = _kernel_diag(K, center_indices)

    for idx, c in enumerate(center_indices):
        # K[:, c] column
        if sparse.issparse(K):
            col = np.asarray(K[:, c].todense()).ravel()
        else:
            col = K[:, c]
        d = K_diag + c_diags[idx] - 2.0 * col
        d = np.maximum(d, 0.0)
        dist = np.minimum(dist, d)

    return dist


def d2_sampling(K, W, k, rng):
    """D2-sampling (k-means++ in kernel space).

    Returns array of (k+2) center indices.
    """
    n = K.shape[0]
    K_diag = _kernel_diag(K)
    W_diag = np.asarray(W.diagonal()).ravel() if sparse.issparse(W) else np.diag(W)

    # x* = argmin K[x,x] (minimum self-affinity)
    x_star = int(np.argmin(K_diag))

    # Draw first point uniformly at random
    x0 = rng.integers(0, n)
    centers = [x0, x_star]

    # Compute initial distances
    dist = _batch_distances_to_centers(K, K_diag, centers)

    for _ in range(k):
        # Weighted contributions
        contributions = W_diag * dist
        total = contributions.sum()
        if total <= 0:
            # All points are at distance 0 — sample uniformly
            new_c = rng.integers(0, n)
        else:
            probs = contributions / total
            new_c = int(rng.choice(n, p=probs))

        centers.append(new_c)

        # Update distances with new center
        c_diag = K[new_c, new_c]
        if sparse.issparse(K):
            col = np.asarray(K[:, new_c].todense()).ravel()
        else:
            col = K[:, new_c]
        new_dist = K_diag + c_diag - 2.0 * col
        new_dist = np.maximum(new_dist, 0.0)
        dist = np.minimum(dist, new_dist)

    return np.array(centers)


def build_coreset(K, W, k, m, rng):
    """Construct an epsilon-coreset of size m for kernel k-means.

    Returns (coreset_indices, coreset_weights) where coreset_weights
    is a 1-d array of length m.
    """
    n = K.shape[0]
    K_diag = _kernel_diag(K)
    W_diag = np.asarray(W.diagonal()).ravel() if sparse.issparse(W) else np.diag(W)

    # Step 1: D2-sampling
    centers = d2_sampling(K, W, k, rng)

    # Step 2: Assign each point to nearest center & compute costs
    dist = _batch_distances_to_centers(K, K_diag, centers)
    assignments = np.zeros(n, dtype=int)

    # Find nearest center for each point
    for idx, c in enumerate(centers):
        c_diag = K[c, c]
        if sparse.issparse(K):
            col = np.asarray(K[:, c].todense()).ravel()
        else:
            col = K[:, c]
        d = K_diag + c_diag - 2.0 * col
        d = np.maximum(d, 0.0)
        mask = np.isclose(d, dist)
        assignments[mask] = idx

    # Cost of each point
    cost = W_diag * dist
    total_cost = cost.sum()

    # Step 3: Compute sensitivities
    # Cluster weights
    num_centers = len(centers)
    cluster_weights = np.zeros(num_centers)
    for idx in range(num_centers):
        mask = assignments == idx
        cluster_weights[idx] = W_diag[mask].sum()

    # Sensitivity: sigma_x = cost_x / total_cost + w_x / W_{cluster(x)}
    if total_cost > 1e-12:
        sensitivity = cost / total_cost
    else:
        sensitivity = np.ones(n) / n

    for i in range(n):
        cw = cluster_weights[assignments[i]]
        if cw > 0:
            sensitivity[i] += W_diag[i] / cw

    # Step 4: Sample m points, ensuring we get m unique indices
    # Add a small epsilon floor to probabilities to prevent infinite weights
    eps = 1.0 / (n * m)
    sensitivity = sensitivity + eps
    probs = sensitivity / sensitivity.sum()

    # Sample without replacement to guarantee unique indices
    # If m >= n, just use all points
    m_actual = min(m, n)
    sampled = rng.choice(n, size=m_actual, replace=False, p=probs)

    # Step 5: Compute coreset weights: w'_x = W[x] / (m * p_x)
    coreset_weights = W_diag[sampled] / (probs[sampled] * m_actual)

    # Clip extreme weights: cap at 95th percentile to suppress outliers
    # while preserving the ordering and relative structure of weights
    p95 = np.percentile(coreset_weights, 95)
    if p95 > 0:
        coreset_weights = np.minimum(coreset_weights, p95)

    return sampled, coreset_weights
