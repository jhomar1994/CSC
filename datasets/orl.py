"""ORL (Olivetti) Faces dataset -> k-NN graph."""

import numpy as np
from scipy import sparse
from sklearn.datasets import fetch_olivetti_faces
from sklearn.neighbors import kneighbors_graph


def load_orl(k_nn=10):
    """Load Olivetti faces and build a k-NN similarity graph.

    Returns (A, labels) where A is a sparse symmetric adjacency matrix.
    """
    data = fetch_olivetti_faces()
    X = data.data  # (400, 4096)
    labels = data.target  # 40 classes

    # Build k-NN graph (binary connectivity)
    A = kneighbors_graph(X, n_neighbors=k_nn, mode='connectivity', include_self=False)

    # Symmetrize
    A = A + A.T
    A = (A > 0).astype(np.float64)
    A = sparse.csr_matrix(A)

    return A, labels
