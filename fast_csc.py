import numpy as np
from scipy import sparse
from sklearn.cluster import SpectralClustering
from kernels import graph_to_kernel

def fast_build_coreset(W_diag, m, rng):
    """
    Subsamples nodes proportionally to their normalized graph degree (W_diag).
    This runs in strict O(N) avoiding the iterative sensitivity mapping of exact CSC.
    """
    n = len(W_diag)
    m_actual = min(m, n)
    eps = 1.0 / (n * m)
    probs = W_diag + eps
    probs = probs / probs.sum()
    
    sampled = rng.choice(n, size=m_actual, replace=False, p=probs)
    coreset_weights = W_diag[sampled] / (probs[sampled] * m_actual)
    p95 = np.percentile(coreset_weights, 95)
    if p95 > 0:
        coreset_weights = np.minimum(coreset_weights, p95)
    return sampled, coreset_weights

def _fast_assign_labels(A, coreset_indices, coreset_labels, k):
    """
    Assign labels propagating through the sparse graph adjacency matrix.
    Vectorized O(|E|) operations.
    """
    n = A.shape[0]
    labels = np.zeros(n, dtype=int)
    
    A_subset = A[:, coreset_indices]
    if sparse.issparse(A_subset):
        A_subset = A_subset.tocsr()
    
    m = len(coreset_indices)
    Y_c = np.zeros((m, k))
    Y_c[np.arange(m), coreset_labels] = 1.0
    
    # Fast row-wise sum of directly connected coreset labels
    votes = A_subset @ Y_c
    
    # Fallback and masked assignment
    max_votes = votes.max(axis=1)
    if sparse.issparse(max_votes):
        max_votes = max_votes.toarray().ravel()
    
    mask_has_votes = max_votes > 0
    
    # Assign isolated points to largest generic cluster or randomly
    labels[:] = 0 
    
    # Replace valid nodes with highest voting cluster ID
    labels[mask_has_votes] = np.argmax(votes[mask_has_votes], axis=1)
    labels[coreset_indices] = coreset_labels
    return labels

def fast_csc_cluster(A, k, coreset_size, rng):
    """
    Fast Coreset Spectral Clustering.
    """
    K, W = graph_to_kernel(A)
    W_diag = np.asarray(W.diagonal()).ravel()
    
    coreset_indices, coreset_weights = fast_build_coreset(W_diag, coreset_size, rng)
    
    K_sub = K[np.ix_(coreset_indices, coreset_indices)]
    if sparse.issparse(K_sub):
        K_sub = K_sub.toarray()
        
    sqrt_w = np.sqrt(coreset_weights)
    A_H = sqrt_w[:, None] * K_sub * sqrt_w[None, :]
    A_H = (A_H + A_H.T) / 2.0
    A_H = np.nan_to_num(A_H, nan=0.0, posinf=0.0, neginf=0.0)
    A_H = np.maximum(A_H, 0.0)
    np.fill_diagonal(A_H, 0.0)
    
    max_val = A_H.max()
    if max_val > 0:
        A_H = A_H / max_val
        
    m = len(coreset_indices)
    actual_k = min(k, m)
    if m <= actual_k + 1:
        coreset_labels = np.arange(m) % actual_k
    else:
        sc = SpectralClustering(
            n_clusters=actual_k, affinity='precomputed',
            assign_labels='kmeans', random_state=int(rng.integers(0, 2**31)), n_init=10
        )
        sc.fit(A_H)
        coreset_labels = sc.labels_
        
    labels = _fast_assign_labels(A, coreset_indices, coreset_labels, actual_k)
    return labels
