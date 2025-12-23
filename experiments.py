"""
Phase 6: Experimental Framework for DHHO Influence Maximization.

This module provides a comprehensive experimental framework for running
comparative experiments between DHHO and baseline algorithms. It handles:
- Running experiments across multiple seed sizes
- Collecting results (spread, runtime, convergence)
- Statistical analysis and comparison
- Exporting results to CSV

The framework supports running multiple independent runs for variance
estimation and statistical significance testing.
"""

from __future__ import annotations

import csv
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from baselines import BinaryPSO, CuckooSearch, DegreeHeuristic, GreedyCELF
from data_preprocessing import PreprocessedGraph
from dhho_algorithm import create_dhho_optimizer
from ssv_calculator import create_ssv_calculator

LOGGER = logging.getLogger(__name__)


@dataclass
class ExperimentResult:
    """Container for a single experiment run result."""

    algorithm: str
    seed_size: int
    run_id: int
    spread: float
    runtime: float
    convergence_history: List[float] = field(default_factory=list)
    selected_seeds: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert result to dictionary for CSV export."""
        return {
            "algorithm": self.algorithm,
            "seed_size": self.seed_size,
            "run_id": self.run_id,
            "spread": self.spread,
            "runtime": self.runtime,
            "num_seeds": len(self.selected_seeds),
            "initial_fitness": self.convergence_history[0] if self.convergence_history else 0.0,
            "final_fitness": self.convergence_history[-1] if self.convergence_history else 0.0,
            "improvement": (
                self.convergence_history[-1] - self.convergence_history[0]
                if len(self.convergence_history) >= 2
                else 0.0
            ),
            "convergence_length": len(self.convergence_history),
        }


@dataclass
class ExperimentConfig:
    """Configuration for experimental runs."""

    seed_sizes: List[int] = field(default_factory=lambda: [10, 20, 25, 30, 50])
    num_runs: int = 3
    population_size: int = 30
    max_iterations: int = 200
    diffusion_model: str = "IC"
    ssv_max_depth: int = 6
    ssv_propagation_prob: float = 0.01
    random_seed: Optional[int] = None
    output_dir: Path = Path("./results")
    run_baselines: bool = True
    run_dhho: bool = True


class ExperimentRunner:
    """
    Runner for comprehensive influence maximization experiments.

    Supports running DHHO and baseline algorithms across multiple
    seed sizes with multiple independent runs for statistical validation.
    """

    def __init__(
        self,
        preprocessed: PreprocessedGraph,
        config: ExperimentConfig,
    ):
        """
        Initialize experiment runner.

        Args:
            preprocessed: Preprocessed graph data.
            config: Experiment configuration.
        """
        self.preprocessed = preprocessed
        self.config = config
        self.results: List[ExperimentResult] = []

        # Create SSV calculator
        self.calculator = create_ssv_calculator(
            preprocessed,
            model=config.diffusion_model,
            max_depth=config.ssv_max_depth,
            propagation_prob=config.ssv_propagation_prob,
            random_seed=config.random_seed,
        )

        # Create output directory
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

    def run_dhho(
        self, seed_size: int, run_id: int, random_seed: Optional[int] = None
    ) -> ExperimentResult:
        """
        Run DHHO algorithm for a single experiment.

        Args:
            seed_size: Number of seeds (k).
            run_id: Run identifier for this experiment.
            random_seed: Optional random seed for this run.

        Returns:
            ExperimentResult containing results.
        """
        LOGGER.info(
            "Running DHHO: k=%d, run=%d/%d",
            seed_size,
            run_id,
            self.config.num_runs,
        )

        run_seed = (random_seed or self.config.random_seed or 0) + run_id * 1000

        optimizer = create_dhho_optimizer(
            self.preprocessed,
            calculator=self.calculator,
            population_size=self.config.population_size,
            max_iterations=self.config.max_iterations,
            seed_size=seed_size,
            random_seed=run_seed,
        )

        start_time = time.time()
        # Use random initialization as per base HHO paper
        # (degree and hybrid are our additions for comparison)
        best_solution, fitness_history = optimizer.optimize(strategy="random")
        runtime = time.time() - start_time

        result = ExperimentResult(
            algorithm="DHHO",
            seed_size=seed_size,
            run_id=run_id,
            spread=best_solution.fitness,
            runtime=runtime,
            convergence_history=fitness_history,
            selected_seeds=list(best_solution.seeds),
        )

        LOGGER.info(
            "DHHO completed: k=%d, run=%d, spread=%.2f, time=%.2fs",
            seed_size,
            run_id,
            result.spread,
            runtime,
        )

        return result

    def run_greedy(
        self, seed_size: int, run_id: int, random_seed: Optional[int] = None
    ) -> ExperimentResult:
        """
        Run Greedy CELF algorithm for a single experiment.

        Args:
            seed_size: Number of seeds (k).
            run_id: Run identifier for this experiment.
            random_seed: Optional random seed for this run.

        Returns:
            ExperimentResult containing results.
        """
        LOGGER.info(
            "Running Greedy CELF: k=%d, run=%d/%d",
            seed_size,
            run_id,
            self.config.num_runs,
        )

        run_seed = (random_seed or self.config.random_seed or 0) + run_id * 1000

        greedy = GreedyCELF(
            self.preprocessed,
            calculator=self.calculator,
            seed_size=seed_size,
            random_seed=run_seed,
        )

        start_time = time.time()
        seeds, spread = greedy.select_seeds()
        runtime = time.time() - start_time

        result = ExperimentResult(
            algorithm="Greedy_CELF",
            seed_size=seed_size,
            run_id=run_id,
            spread=spread,
            runtime=runtime,
            selected_seeds=seeds,
        )

        LOGGER.info(
            "Greedy CELF completed: k=%d, run=%d, spread=%.2f, time=%.2fs",
            seed_size,
            run_id,
            result.spread,
            runtime,
        )

        return result

    def run_degree_heuristic(
        self, seed_size: int, run_id: int, random_seed: Optional[int] = None
    ) -> ExperimentResult:
        """
        Run Degree Heuristic for a single experiment.

        Args:
            seed_size: Number of seeds (k).
            run_id: Run identifier for this experiment.
            random_seed: Optional random seed (unused for heuristic).

        Returns:
            ExperimentResult containing results.
        """
        LOGGER.info(
            "Running Degree Heuristic: k=%d, run=%d/%d",
            seed_size,
            run_id,
            self.config.num_runs,
        )

        degree_heuristic = DegreeHeuristic(
            self.preprocessed,
            seed_size=seed_size,
        )

        start_time = time.time()
        seeds, spread = degree_heuristic.select_seeds()
        runtime = time.time() - start_time

        result = ExperimentResult(
            algorithm="Degree_Heuristic",
            seed_size=seed_size,
            run_id=run_id,
            spread=spread,
            runtime=runtime,
            selected_seeds=seeds,
        )

        LOGGER.info(
            "Degree Heuristic completed: k=%d, run=%d, spread=%.2f, time=%.2fs",
            seed_size,
            run_id,
            result.spread,
            runtime,
        )

        return result

    def run_pso(
        self, seed_size: int, run_id: int, random_seed: Optional[int] = None
    ) -> ExperimentResult:
        """
        Run Binary PSO for a single experiment.

        Args:
            seed_size: Number of seeds (k).
            run_id: Run identifier for this experiment.
            random_seed: Optional random seed for this run.

        Returns:
            ExperimentResult containing results.
        """
        LOGGER.info(
            "Running Binary PSO: k=%d, run=%d/%d",
            seed_size,
            run_id,
            self.config.num_runs,
        )

        run_seed = (random_seed or self.config.random_seed or 0) + run_id * 1000

        pso = BinaryPSO(
            self.preprocessed,
            calculator=self.calculator,
            seed_size=seed_size,
            population_size=self.config.population_size,
            max_iterations=self.config.max_iterations,
            random_seed=run_seed,
        )

        start_time = time.time()
        seeds, spread, history = pso.optimize()
        runtime = time.time() - start_time

        result = ExperimentResult(
            algorithm="Binary_PSO",
            seed_size=seed_size,
            run_id=run_id,
            spread=spread,
            runtime=runtime,
            convergence_history=history,
            selected_seeds=seeds,
        )

        LOGGER.info(
            "Binary PSO completed: k=%d, run=%d, spread=%.2f, time=%.2fs",
            seed_size,
            run_id,
            result.spread,
            runtime,
        )

        return result

    def run_cuckoo_search(
        self, seed_size: int, run_id: int, random_seed: Optional[int] = None
    ) -> ExperimentResult:
        """
        Run Cuckoo Search for a single experiment.

        Args:
            seed_size: Number of seeds (k).
            run_id: Run identifier for this experiment.
            random_seed: Optional random seed for this run.

        Returns:
            ExperimentResult containing results.
        """
        LOGGER.info(
            "Running Cuckoo Search: k=%d, run=%d/%d",
            seed_size,
            run_id,
            self.config.num_runs,
        )

        run_seed = (random_seed or self.config.random_seed or 0) + run_id * 1000

        cuckoo = CuckooSearch(
            self.preprocessed,
            calculator=self.calculator,
            seed_size=seed_size,
            population_size=self.config.population_size,
            max_iterations=self.config.max_iterations,
            random_seed=run_seed,
        )

        start_time = time.time()
        seeds, spread, history = cuckoo.optimize()
        runtime = time.time() - start_time

        result = ExperimentResult(
            algorithm="Cuckoo_Search",
            seed_size=seed_size,
            run_id=run_id,
            spread=spread,
            runtime=runtime,
            convergence_history=history,
            selected_seeds=seeds,
        )

        LOGGER.info(
            "Cuckoo Search completed: k=%d, run=%d, spread=%.2f, time=%.2fs",
            seed_size,
            run_id,
            result.spread,
            runtime,
        )

        return result

    def run_all_experiments(self) -> List[ExperimentResult]:
        """
        Run all experiments according to configuration.

        Returns:
            List of all experiment results.
        """
        LOGGER.info(
            "Starting comprehensive experiments: %d seed sizes, %d runs each",
            len(self.config.seed_sizes),
            self.config.num_runs,
        )

        results: List[ExperimentResult] = []

        for seed_size in self.config.seed_sizes:
            LOGGER.info("\n" + "=" * 60)
            LOGGER.info("Testing seed size k = %d", seed_size)
            LOGGER.info("=" * 60)

            # Run Degree Heuristic (once per seed size, not per run)
            if self.config.run_baselines:
                result = self.run_degree_heuristic(seed_size, 0)
                results.append(result)

            # Run each algorithm multiple times
            for run_id in range(self.config.num_runs):
                if self.config.run_baselines:
                    # Greedy CELF
                    result = self.run_greedy(seed_size, run_id)
                    results.append(result)

                    # Binary PSO
                    result = self.run_pso(seed_size, run_id)
                    results.append(result)

                    # Cuckoo Search
                    result = self.run_cuckoo_search(seed_size, run_id)
                    results.append(result)

                if self.config.run_dhho:
                    # DHHO
                    result = self.run_dhho(seed_size, run_id)
                    results.append(result)

        self.results = results
        LOGGER.info("\n" + "=" * 60)
        LOGGER.info("All experiments completed. Total runs: %d", len(results))
        LOGGER.info("=" * 60)

        return results

    def save_results_csv(self, filename: str = "experiment_results.csv") -> Path:
        """
        Save experiment results to CSV file.

        Args:
            filename: Output CSV filename.

        Returns:
            Path to saved CSV file.
        """
        if not self.results:
            LOGGER.warning("No results to save. Run experiments first.")
            return None

        output_path = self.config.output_dir / filename

        # Convert results to DataFrame
        data = [result.to_dict() for result in self.results]
        df = pd.DataFrame(data)

        # Save to CSV
        df.to_csv(output_path, index=False)
        LOGGER.info("Results saved to %s", output_path)

        return output_path

    def save_results_pickle(self, filename: str = "experiment_results.pkl") -> Path:
        """
        Save full experiment results (including convergence history) to pickle file.

        Args:
            filename: Output pickle filename.

        Returns:
            Path to saved pickle file.
        """
        if not self.results:
            LOGGER.warning("No results to save. Run experiments first.")
            return None

        import pickle
        
        output_path = self.config.output_dir / filename
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'wb') as f:
            pickle.dump(self.results, f)
        
        LOGGER.info("Full results (with convergence history) saved to %s", output_path)
        return output_path

    def generate_summary_statistics(self) -> pd.DataFrame:
        """
        Generate summary statistics across all runs.

        Returns:
            DataFrame with aggregated statistics (mean, std, min, max) per algorithm and seed size.
        """
        if not self.results:
            LOGGER.warning("No results to summarize. Run experiments first.")
            return None

        df = pd.DataFrame([result.to_dict() for result in self.results])

        # Group by algorithm and seed size
        summary = (
            df.groupby(["algorithm", "seed_size"])
            .agg(
                {
                    "spread": ["mean", "std", "min", "max"],
                    "runtime": ["mean", "std", "min", "max"],
                }
            )
            .round(2)
        )

        return summary

    def compare_algorithms(self) -> pd.DataFrame:
        """
        Compare algorithms by computing performance metrics.

        Returns:
            DataFrame with comparison metrics.
        """
        if not self.results:
            LOGGER.warning("No results to compare. Run experiments first.")
            return None

        df = pd.DataFrame([result.to_dict() for result in self.results])

        # Compute averages per algorithm and seed size
        comparison = (
            df.groupby(["algorithm", "seed_size"])
            .agg(
                {
                    "spread": "mean",
                    "runtime": "mean",
                }
            )
            .reset_index()
        )

        # Compute spread per second (efficiency metric)
        comparison["spread_per_second"] = (
            comparison["spread"] / comparison["runtime"]
        ).round(2)

        return comparison


__all__ = [
    "ExperimentConfig",
    "ExperimentResult",
    "ExperimentRunner",
]





