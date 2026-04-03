"""Baseline: sklearn Spectral Clustering wrapper."""

from sklearn.cluster import SpectralClustering


def sklearn_spectral_cluster(A, k, random_state=42):
    """Run sklearn's SpectralClustering on the full adjacency matrix."""
    sc = SpectralClustering(
        n_clusters=k,
        affinity='precomputed',
        assign_labels='kmeans',
        random_state=random_state,
        n_init=10,
    )
    sc.fit(A)
    return sc.labels_
