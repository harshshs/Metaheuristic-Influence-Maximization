"""
Generate convergence plots for the full Twitter dataset.

This script will:
1. Load the full dataset (all edges)
2. Run experiments with convergence tracking
3. Generate convergence plots for all seed sizes

Note: This will take several hours to complete.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from data_preprocessing import load_and_preprocess_graph
from experiments import ExperimentConfig, ExperimentRunner
from visualization import VisualizationGenerator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
LOGGER = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate convergence plots for full Twitter dataset."
    )
    parser.add_argument(
        "--seed-sizes",
        type=int,
        nargs="+",
        default=[10, 20, 25, 30, 50],
        help="Seed sizes (k values) to run experiments for (default: 10 20 25 30 50).",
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
        help="Maximum iterations (default: 100).",
    )
    parser.add_argument(
        "--data-file",
        type=Path,
        default=Path("twitter_combined.txt"),
        help="Path to Twitter SNAP dataset.",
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
        help="Directory for experiment outputs (default: ./results).",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Base random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--skip-preprocessing",
        action="store_true",
        help="Skip preprocessing if cached data exists.",
    )
    
    args = parser.parse_args()

    LOGGER.info("=" * 70)
    LOGGER.info("Full Dataset Convergence Plot Generation")
    LOGGER.info("=" * 70)
    LOGGER.info("Dataset: Full Twitter SNAP (81,306 nodes, 1,768,149 edges)")
    LOGGER.info("Seed sizes: %s", args.seed_sizes)
    LOGGER.info("Runs per seed: %d", args.num_runs)
    LOGGER.info("Population size: %d", args.population_size)
    LOGGER.info("Max iterations: %d", args.max_iterations)
    LOGGER.info("=" * 70)
    LOGGER.info("")

    if not args.data_file.exists():
        raise FileNotFoundError(f"Dataset not found: {args.data_file}")

    # Step 1: Load and preprocess full dataset
    if not args.skip_preprocessing:
        LOGGER.info("Step 1: Loading and preprocessing FULL dataset...")
        LOGGER.info("This may take 30 minutes to 3 hours...")
        preprocessed = load_and_preprocess_graph(
            args.data_file,
            max_edges=None,  # Full dataset
        )
        LOGGER.info(
            "Preprocessing complete: %d nodes, %d edges",
            preprocessed.graph.number_of_nodes(),
            preprocessed.graph.number_of_edges(),
        )
    else:
        LOGGER.info("Skipping preprocessing (using cached data)")
        # In practice, you'd load from cache here
        raise NotImplementedError("Cache loading not implemented. Run without --skip-preprocessing first.")

    # Step 2: Run experiments with convergence tracking
    LOGGER.info("")
    LOGGER.info("Step 2: Running experiments with convergence tracking...")
    LOGGER.info("This will take 2-8 hours depending on dataset size...")
    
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
    results = runner.run_all_experiments()

    # Save results
    csv_path = runner.save_results_csv("experiment_results_full_dataset.csv")
    if csv_path:
        LOGGER.info("Results saved to: %s", csv_path)
    
    # Also save full results with convergence history for future plotting
    pickle_path = runner.save_results_pickle("experiment_results_full_dataset.pkl")
    if pickle_path:
        LOGGER.info("Full results (with convergence history) saved to: %s", pickle_path)

    # Step 3: Generate convergence plots
    LOGGER.info("")
    LOGGER.info("Step 3: Generating convergence plots...")
    
    viz = VisualizationGenerator(results, output_dir=args.plots_dir)
    
    plot_paths = {}
    for seed in args.seed_sizes:
        filename = f"convergence_full_dataset_k{seed}.png"
        LOGGER.info("Generating convergence plot for k=%d -> %s", seed, filename)
        plot_path = viz.plot_convergence_comparison(seed_size=seed, filename=filename)
        if plot_path:
            plot_paths[seed] = plot_path

    # Also generate a combined convergence plot
    LOGGER.info("Generating combined convergence comparison plot...")
    combined_path = viz.plot_convergence_comparison(
        seed_size=args.seed_sizes[0],  # Use first seed size
        filename="convergence_full_dataset_comparison.png"
    )
    if combined_path:
        plot_paths["comparison"] = combined_path

    LOGGER.info("")
    LOGGER.info("=" * 70)
    LOGGER.info("Convergence plots generated successfully!")
    LOGGER.info("=" * 70)
    LOGGER.info("Generated plots:")
    for name, path in plot_paths.items():
        LOGGER.info("  %s: %s", name, path)
    LOGGER.info("=" * 70)


if __name__ == "__main__":
    main()

