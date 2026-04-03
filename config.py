"""Central configuration for all experiments."""

import numpy as np

RANDOM_SEED = 42

# --- LFR Benchmark ---
LFR_CONFIG = {
    "n_per_cluster": 300,
    "tau1": 2.5,
    "tau2": 1.5,
    "mu": 0.3,
    "average_degree": 15,
    "min_community": 100,
    "max_community": 600,
    "k_values": [3, 5, 7, 10],
    "coreset_ratio": 0.10,  # 10% of n for enough coverage
    "n_repeats": 5,
}

# --- ORL Faces ---
ORL_CONFIG = {
    "k_nn": 15,
    "n_clusters": 40,
    "coreset_sizes": [50, 80, 100, 150, 200, 250, 300, 350],
    "n_repeats": 10,
}

# --- Fashion-MNIST ---
FMNIST_CONFIG = {
    "k_nn": 50,
    "n_clusters": 10,
    "coreset_sizes": [100, 200, 500, 1000, 2000, 3500, 5000, 7000],
    "n_repeats": 5,
    "subsample": 20000,  # subsample to keep it feasible on average hardware
}
