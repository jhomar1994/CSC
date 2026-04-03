"""Master script: run all experiments and generate figures."""

import sys
import os
import pickle
import argparse

sys.path.insert(0, os.path.dirname(__file__))

RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')


def save_results(results, name):
    """Save experiment results to disk."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f'{name}_results.pkl')
    with open(path, 'wb') as f:
        pickle.dump(results, f)
    print(f"Results saved to: {path}")


def load_results(name):
    """Load experiment results from disk."""
    path = os.path.join(RESULTS_DIR, f'{name}_results.pkl')
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)


def run_lfr():
    """Run LFR experiment."""
    from experiments.run_lfr import run_lfr_experiment
    print("\n" + "=" * 60)
    print("  EXPERIMENT: LFR Benchmark (varying k)")
    print("=" * 60)
    results = run_lfr_experiment()
    save_results(results, 'lfr')
    return results


def run_orl():
    """Run ORL experiment."""
    from experiments.run_orl import run_orl_experiment
    print("\n" + "=" * 60)
    print("  EXPERIMENT: ORL Faces (varying coreset size)")
    print("=" * 60)
    results = run_orl_experiment()
    save_results(results, 'orl')
    return results


def run_fmnist():
    """Run Fashion-MNIST experiment."""
    from experiments.run_fashion_mnist import run_fmnist_experiment
    print("\n" + "=" * 60)
    print("  EXPERIMENT: Fashion-MNIST (varying coreset size)")
    print("=" * 60)
    results = run_fmnist_experiment()
    save_results(results, 'fmnist')
    return results


def generate_figures(lfr_results=None, orl_results=None, fmnist_results=None):
    """Generate all figures from results."""
    from plotting.figures import plot_all
    print("\n" + "=" * 60)
    print("  GENERATING FIGURES")
    print("=" * 60)
    plot_all(lfr_results, orl_results, fmnist_results, save=True)
    print("All figures saved to results/")


def main():
    parser = argparse.ArgumentParser(
        description='Run CSC experiments and generate figures.'
    )
    parser.add_argument('--experiments', nargs='*',
                        choices=['lfr', 'orl', 'fmnist', 'all'],
                        default=['all'],
                        help='Which experiments to run (default: all)')
    parser.add_argument('--plot-only', action='store_true',
                        help='Only generate figures from saved results')
    args = parser.parse_args()

    experiments = args.experiments
    if 'all' in experiments:
        experiments = ['lfr', 'orl', 'fmnist']

    lfr_results = None
    orl_results = None
    fmnist_results = None

    if args.plot_only:
        # Load saved results
        lfr_results = load_results('lfr')
        orl_results = load_results('orl')
        fmnist_results = load_results('fmnist')

        if all(r is None for r in [lfr_results, orl_results, fmnist_results]):
            print("No saved results found. Run experiments first.")
            return
    else:
        # Run experiments
        if 'lfr' in experiments:
            lfr_results = run_lfr()

        if 'orl' in experiments:
            orl_results = run_orl()

        if 'fmnist' in experiments:
            fmnist_results = run_fmnist()

    # Generate figures
    generate_figures(lfr_results, orl_results, fmnist_results)

    print("\n" + "=" * 60)
    print("  DONE")
    print("=" * 60)


if __name__ == '__main__':
    main()
