"""
Phase 8: Main Integration Script for DHHO Influence Maximization.

This script orchestrates the entire DHHO Influence Maximization pipeline:
1. Load and preprocess Twitter dataset
2. Run experiments for all algorithms
3. Generate convergence plots
4. Create results summary table
5. Output final report

Usage:
    python main.py [options]

Options:
    --seed-sizes: Comma-separated list of seed sizes (default: 10,20,30,50)
    --num-runs: Number of independent runs (default: 3)
    --population-size: Population size N (default: 30)
    --max-iterations: Maximum iterations T (default: 200)
    --model: Diffusion model IC or LT (default: IC)
    --max-edges: Maximum number of edges to load (default: 10000)
    --skip-preprocessing: Skip preprocessing if cached data exists
    --skip-experiments: Skip experiments and only generate plots
    --skip-plots: Skip plot generation
    --output-dir: Output directory for results (default: ./results)
    --plots-dir: Output directory for plots (default: ./plots)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List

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


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="DHHO Influence Maximization - Main Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--seed-sizes",
        type=str,
        default="10,20,25,30,50",
        help="Comma-separated list of seed sizes (e.g., '10,20,25,30,50')",
    )

    parser.add_argument(
        "--num-runs",
        type=int,
        default=3,
        help="Number of independent runs per algorithm",
    )

    parser.add_argument(
        "--population-size",
        type=int,
        default=30,
        help="Population size N for evolutionary algorithms",
    )

    parser.add_argument(
        "--max-iterations",
        type=int,
        default=200,
        help="Maximum number of iterations T",
    )

    parser.add_argument(
        "--model",
        type=str,
        default="IC",
        choices=["IC", "LT"],
        help="Diffusion model: IC (Independent Cascade) or LT (Linear Threshold)",
    )

    parser.add_argument(
        "--max-edges",
        type=int,
        default=None,
        nargs='?',
        const=None,
        help="Maximum number of edges to load from dataset (omit for full dataset)",
    )

    parser.add_argument(
        "--ssv-max-depth",
        type=int,
        default=6,
        help="Maximum depth for SSV calculator (BFS depth)",
    )

    parser.add_argument(
        "--ssv-propagation-prob",
        type=float,
        default=0.01,
        help="Propagation probability for IC model in SSV",
    )

    parser.add_argument(
        "--data-file",
        type=str,
        default="twitter_combined.txt",
        help="Path to Twitter dataset file",
    )

    parser.add_argument(
        "--skip-preprocessing",
        action="store_true",
        help="Skip preprocessing if cached data exists",
    )

    parser.add_argument(
        "--skip-experiments",
        action="store_true",
        help="Skip experiments and only generate plots (requires existing results)",
    )

    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip plot generation",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="./results",
        help="Output directory for results",
    )

    parser.add_argument(
        "--plots-dir",
        type=str,
        default="./plots",
        help="Output directory for plots",
    )

    parser.add_argument(
        "--cache-dir",
        type=str,
        default="./cache",
        help="Cache directory for preprocessing",
    )

    parser.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )

    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    return parser.parse_args()


def parse_seed_sizes(seed_sizes_str: str) -> List[int]:
    """Parse comma-separated seed sizes string."""
    try:
        return [int(s.strip()) for s in seed_sizes_str.split(",") if s.strip()]
    except ValueError as e:
        LOGGER.error("Invalid seed sizes format: %s", seed_sizes_str)
        raise


def main() -> int:
    """Main entry point for the DHHO Influence Maximization pipeline."""
    args = parse_arguments()

    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    LOGGER.info("=" * 70)
    LOGGER.info("DHHO Influence Maximization - Main Pipeline")
    LOGGER.info("=" * 70)

    # Parse seed sizes
    try:
        seed_sizes = parse_seed_sizes(args.seed_sizes)
    except ValueError:
        return 1

    LOGGER.info("Configuration:")
    LOGGER.info("  Seed sizes: %s", seed_sizes)
    LOGGER.info("  Number of runs: %d", args.num_runs)
    LOGGER.info("  Population size: %d", args.population_size)
    LOGGER.info("  Max iterations: %d", args.max_iterations)
    LOGGER.info("  Diffusion model: %s", args.model)
    if args.max_edges is not None:
        LOGGER.info("  Max edges: %d", args.max_edges)
    else:
        LOGGER.info("  Max edges: None (full dataset)")
    LOGGER.info("  SSV max depth: %d", args.ssv_max_depth)
    LOGGER.info("  SSV propagation prob: %.3f", args.ssv_propagation_prob)
    LOGGER.info("  Output directory: %s", args.output_dir)
    LOGGER.info("  Plots directory: %s", args.plots_dir)
    LOGGER.info("")

    # Step 1: Load and preprocess data
    if not args.skip_preprocessing:
        LOGGER.info("=" * 70)
        LOGGER.info("Step 1: Loading and Preprocessing Data")
        LOGGER.info("=" * 70)

        data_file = Path(args.data_file)
        if not data_file.exists():
            LOGGER.error("Data file not found: %s", data_file)
            return 1

        try:
            preprocessed = load_and_preprocess_graph(
                data_file,
                max_edges=args.max_edges,
                cache_dir=Path(args.cache_dir),
            )
            LOGGER.info(
                "Preprocessing complete: %d nodes, %d edges",
                preprocessed.graph.number_of_nodes(),
                preprocessed.graph.number_of_edges(),
            )
        except Exception as e:
            LOGGER.error("Error during preprocessing: %s", e, exc_info=args.verbose)
            return 1
    else:
        LOGGER.info("Skipping preprocessing (using cached data)")
        # Try to load cached data (simplified - in practice, you'd load from cache)
        LOGGER.warning("Skip preprocessing mode requires manual cache loading")
        return 1

    # Step 2: Run experiments
    if not args.skip_experiments:
        LOGGER.info("")
        LOGGER.info("=" * 70)
        LOGGER.info("Step 2: Running Experiments")
        LOGGER.info("=" * 70)

        config = ExperimentConfig(
            seed_sizes=seed_sizes,
            num_runs=args.num_runs,
            population_size=args.population_size,
            max_iterations=args.max_iterations,
            diffusion_model=args.model,
            ssv_max_depth=args.ssv_max_depth,
            ssv_propagation_prob=args.ssv_propagation_prob,
            random_seed=args.random_seed,
            output_dir=Path(args.output_dir),
            run_baselines=True,
            run_dhho=True,
        )

        try:
            runner = ExperimentRunner(preprocessed, config)
            results = runner.run_all_experiments()

            LOGGER.info("")
            LOGGER.info("Experiments completed: %d total runs", len(results))

            # Save results
            csv_path = runner.save_results_csv("experiment_results.csv")
            if csv_path:
                LOGGER.info("Results saved to: %s", csv_path)

            # Generate summary statistics
            LOGGER.info("")
            LOGGER.info("Summary Statistics:")
            summary = runner.generate_summary_statistics()
            if summary is not None:
                print(summary)

            # Compare algorithms
            LOGGER.info("")
            LOGGER.info("Algorithm Comparison:")
            comparison = runner.compare_algorithms()
            if comparison is not None:
                print(comparison.to_string())

        except Exception as e:
            LOGGER.error("Error during experiments: %s", e, exc_info=args.verbose)
            return 1
    else:
        LOGGER.info("Skipping experiments (loading existing results)")
        # Load existing results from CSV
        results_csv = Path(args.output_dir) / "experiment_results.csv"
        if not results_csv.exists():
            LOGGER.error("Results file not found: %s", results_csv)
            LOGGER.error("Cannot skip experiments without existing results")
            return 1

        LOGGER.info("Loading results from: %s", results_csv)
        # In practice, you'd load results from CSV here
        results = []  # Placeholder

    # Step 3: Generate visualizations
    if not args.skip_plots and results:
        LOGGER.info("")
        LOGGER.info("=" * 70)
        LOGGER.info("Step 3: Generating Visualizations")
        LOGGER.info("=" * 70)

        try:
            visualizer = VisualizationGenerator(
                results,
                output_dir=Path(args.plots_dir),
            )

            plots = visualizer.generate_all_plots()

            LOGGER.info("")
            LOGGER.info("Generated plots:")
            for plot_name, plot_path in plots.items():
                if plot_path:
                    LOGGER.info("  %s: %s", plot_name, plot_path)

        except Exception as e:
            LOGGER.error("Error generating plots: %s", e, exc_info=args.verbose)
            # Don't fail the entire pipeline if plotting fails
            LOGGER.warning("Continuing despite plot generation errors")

    # Final summary
    LOGGER.info("")
    LOGGER.info("=" * 70)
    LOGGER.info("Pipeline Complete")
    LOGGER.info("=" * 70)
    LOGGER.info("Results directory: %s", args.output_dir)
    LOGGER.info("Plots directory: %s", args.plots_dir)
    LOGGER.info("")

    return 0


if __name__ == "__main__":
    sys.exit(main())


