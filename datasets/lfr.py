"""LFR Benchmark graph generation."""

import numpy as np
from scipy import sparse
import networkx as nx


def generate_lfr(k, n_per_cluster=200, tau1=2.5, tau2=1.5, mu=0.3,
                 average_degree=15, min_community=50, max_community=500,
                 seed=42, max_retries=5):
    """Generate an LFR benchmark graph with approximately k communities.

    Returns (A, labels) where A is a sparse adjacency matrix and labels
    is an array of community assignments.
    """
    n = k * n_per_cluster

    for attempt in range(max_retries):
        try:
            G = nx.generators.community.LFR_benchmark_graph(
                n=n,
                tau1=tau1,
                tau2=tau2,
                mu=mu + attempt * 0.02,  # slightly relax mu on retry
                average_degree=min(average_degree, n // 2),
                min_community=min_community,
                max_community=max_community,
                seed=seed + attempt,
            )
            break
        except (nx.ExceededMaxIterations, ValueError):
            if attempt == max_retries - 1:
                raise
            continue

    # Extract communities
    communities = {frozenset(G.nodes[v]['community']) for v in G}
    community_list = sorted(communities, key=lambda c: min(c))

    # Build label mapping: assign each node to its community
    node_to_label = {}
    for label_idx, comm in enumerate(community_list):
        for node in comm:
            if node not in node_to_label:
                node_to_label[node] = label_idx

    # Build adjacency and labels arrays
    nodes = sorted(G.nodes())
    labels = np.array([node_to_label.get(n, 0) for n in nodes])

    A = nx.to_scipy_sparse_array(G, nodelist=nodes, format='csr')
    A = A.astype(np.float64)

    # Make symmetric (should already be, but ensure)
    A = A + A.T
    A = (A > 0).astype(np.float64)
    A = sparse.csr_matrix(A)

    return A, labels
