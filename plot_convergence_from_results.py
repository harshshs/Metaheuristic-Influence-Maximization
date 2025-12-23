"""
Alternative: Generate convergence plots from existing results if available.

This script attempts to load existing experiment results and generate plots.
If results don't have convergence history, it will inform the user.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import List, Optional

from experiments import ExperimentResult
from visualization import VisualizationGenerator

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)


def load_results_from_pickle(pickle_path: Path) -> Optional[List[ExperimentResult]]:
    """Load ExperimentResult objects from pickle file if it exists."""
    if not pickle_path.exists():
        return None
    
    try:
        with open(pickle_path, 'rb') as f:
            results = pickle.load(f)
        LOGGER.info("Loaded %d results from %s", len(results), pickle_path)
        return results
    except Exception as e:
        LOGGER.error("Error loading pickle file: %s", e)
        return None


def main():
    """Try to generate plots from existing results."""
    results_dir = Path("./results")
    plots_dir = Path("./plots")
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Try to find saved results
    pickle_path = results_dir / "experiment_results.pkl"
    results = load_results_from_pickle(pickle_path)
    
    if results is None:
        LOGGER.warning("No saved results found with convergence history.")
        LOGGER.warning("To generate convergence plots, you need to:")
        LOGGER.warning("1. Run experiments with: python plot_full_dataset_convergence.py")
        LOGGER.warning("2. Or modify experiments.py to save results with pickle")
        LOGGER.warning("")
        LOGGER.warning("The CSV file only contains summary statistics, not convergence history.")
        return
    
    # Check if results have convergence history
    has_history = any(
        result.convergence_history and len(result.convergence_history) > 1
        for result in results
    )
    
    if not has_history:
        LOGGER.warning("Results found but no convergence history available.")
        LOGGER.warning("Need to re-run experiments to capture convergence history.")
        return
    
    # Generate plots
    LOGGER.info("Generating convergence plots from existing results...")
    viz = VisualizationGenerator(results, output_dir=plots_dir)
    
    # Get unique seed sizes
    seed_sizes = sorted(set(result.seed_size for result in results))
    LOGGER.info("Found results for seed sizes: %s", seed_sizes)
    
    for seed_size in seed_sizes:
        filename = f"convergence_full_dataset_k{seed_size}.png"
        LOGGER.info("Generating plot for k=%d...", seed_size)
        viz.plot_convergence_comparison(seed_size=seed_size, filename=filename)
    
    LOGGER.info("Convergence plots generated successfully!")


if __name__ == "__main__":
    main()

