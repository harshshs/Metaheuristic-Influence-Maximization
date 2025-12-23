"""
Utility script to generate convergence plots for specified seed sizes.

This script reruns experiments for the requested seed sizes so that
per-iteration convergence histories are available for plotting. It uses
the same configuration structures as the main pipeline but limits the
seed sizes to the provided values.

Usage:
    python generate_convergence_plots.py --seed-sizes 25 30
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from data_preprocessing import load_and_preprocess_graph
from experiments import ExperimentConfig, ExperimentRunner
from visualization import VisualizationGenerator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate convergence plots for specific seed sizes."
    )
    parser.add_argument(
        "--seed-sizes",
        type=int,
        nargs="+",
        required=True,
        help="Seed sizes (k values) to run experiments for.",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=2,
        help="Number of independent runs per seed size (default: 2).",
    )
    parser.add_argument(
        "--population-size",
        type=int,
        default=30,
        help="Population size for metaheuristics (default: 30).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=100,
        help="Maximum DHHO iterations (default: 100).",
    )
    parser.add_argument(
        "--data-file",
        type=Path,
        default=Path("twitter_combined.txt"),
        help="Path to Twitter SNAP dataset.",
    )
    parser.add_argument(
        "--max-edges",
        type=int,
        default=None,
        help="Limit on edges to load for preprocessing (None = full dataset, default: None).",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=Path("./plots"),
        help="Output directory for plots (default: ./plots).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./results"),
        help="Directory for intermediate experiment outputs.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Base random seed for reproducibility.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.data_file.exists():
        raise FileNotFoundError(f"Dataset not found: {args.data_file}")

    print("Loading preprocessed graph...")
    preprocessed = load_and_preprocess_graph(args.data_file, max_edges=args.max_edges)
    print(
        f"Loaded graph with {preprocessed.graph.number_of_nodes()} nodes and "
        f"{preprocessed.graph.number_of_edges()} edges."
    )

    config = ExperimentConfig(
        seed_sizes=args.seed_sizes,
        num_runs=args.num_runs,
        population_size=args.population_size,
        max_iterations=args.max_iterations,
        diffusion_model="IC",
        ssv_max_depth=6,
        ssv_propagation_prob=0.01,
        random_seed=args.random_seed,
        output_dir=args.output_dir,
        run_baselines=True,
        run_dhho=True,
    )

    runner = ExperimentRunner(preprocessed, config)
    print(f"Running experiments for seed sizes: {args.seed_sizes}")
    results = runner.run_all_experiments()

    viz = VisualizationGenerator(results, output_dir=args.plots_dir)
    for seed in args.seed_sizes:
        filename = f"convergence_k{seed}.png"
        print(f"Generating convergence plot for k={seed} -> {filename}")
        viz.plot_convergence_comparison(seed_size=seed, filename=filename)

    print("Convergence plots generated.")


if __name__ == "__main__":
    main()

