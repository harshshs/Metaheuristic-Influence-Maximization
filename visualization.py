"""
Phase 7: Visualization Utilities for DHHO Influence Maximization.

This module provides comprehensive visualization tools for analyzing and
comparing algorithm performance. It generates publication-quality plots including:
- Convergence comparison (all algorithms)
- Seed size analysis
- Box plots for spread variance
- Runtime comparisons
- Spread vs seed size trade-offs
- Speedup factors
- SSV accuracy validation

All plots are saved as high-resolution PNG files suitable for publication.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from experiments import ExperimentResult

LOGGER = logging.getLogger(__name__)

# Set style for publication-quality plots
sns.set_style("whitegrid")
sns.set_palette("husl")
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.size"] = 10
plt.rcParams["axes.labelsize"] = 11
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["xtick.labelsize"] = 9
plt.rcParams["ytick.labelsize"] = 9
plt.rcParams["legend.fontsize"] = 9


class VisualizationGenerator:
    """
    Generator for comprehensive visualizations of experiment results.
    """

    def __init__(
        self,
        results: List[ExperimentResult],
        output_dir: Path = Path("./plots"),
    ):
        """
        Initialize visualization generator.

        Args:
            results: List of experiment results.
            output_dir: Directory to save plot files.
        """
        self.results = results
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Convert results to DataFrame for easier manipulation
        self.df = pd.DataFrame([result.to_dict() for result in results])

    def plot_convergence_comparison(
        self,
        seed_size: int = 50,
        algorithms: Optional[List[str]] = None,
        filename: str = "convergence_comparison.png",
    ) -> Path:
        """
        Plot convergence comparison for all algorithms at specified seed size.

        Args:
            seed_size: Seed size to filter results (default: 50).
            algorithms: Optional list of algorithms to plot. If None, plots all.
            filename: Output filename.

        Returns:
            Path to saved plot file.
        """
        LOGGER.info("Generating convergence comparison plot (k=%d)", seed_size)

        # Filter results
        df_filtered = self.df[
            (self.df["seed_size"] == seed_size)
            & (self.df["convergence_length"] > 1)
        ]

        if df_filtered.empty:
            LOGGER.warning("No convergence data found for k=%d", seed_size)
            return None

        # Group by algorithm and extract convergence histories
        if algorithms is None:
            algorithms = df_filtered["algorithm"].unique().tolist()

        fig, ax = plt.subplots(figsize=(10, 6))

        for algorithm in algorithms:
            alg_results = df_filtered[df_filtered["algorithm"] == algorithm]
            if alg_results.empty:
                continue

            # Get convergence histories
            histories = []
            for result in self.results:
                if (
                    result.algorithm == algorithm
                    and result.seed_size == seed_size
                    and result.convergence_history
                ):
                    histories.append(result.convergence_history)

            if not histories:
                continue

            # Align histories to same length (pad or truncate)
            max_len = max(len(h) for h in histories)
            aligned = [
                h + [h[-1]] * (max_len - len(h)) if len(h) < max_len else h[:max_len]
                for h in histories
            ]

            # Compute mean and std
            histories_array = np.array(aligned)
            mean_history = np.mean(histories_array, axis=0)
            std_history = np.std(histories_array, axis=0)

            # Plot
            iterations = np.arange(len(mean_history))
            ax.plot(iterations, mean_history, label=algorithm, linewidth=2)
            ax.fill_between(
                iterations,
                mean_history - std_history,
                mean_history + std_history,
                alpha=0.2,
            )

        ax.set_xlabel("Iteration", fontweight="bold")
        ax.set_ylabel("Spread Value", fontweight="bold")
        ax.set_title(
            f"Convergence Comparison (k={seed_size})", fontweight="bold", fontsize=13
        )
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        output_path = self.output_dir / filename
        plt.savefig(output_path, bbox_inches="tight")
        plt.close()

        LOGGER.info("Convergence plot saved to %s", output_path)
        return output_path

    def plot_seed_size_analysis(
        self,
        algorithm: str = "DHHO",
        filename: str = "seed_size_analysis.png",
    ) -> Path:
        """
        Plot DHHO performance across multiple seed sizes.

        Args:
            algorithm: Algorithm name (default: "DHHO").
            filename: Output filename.

        Returns:
            Path to saved plot file.
        """
        LOGGER.info("Generating seed size analysis plot (%s)", algorithm)

        # Filter results
        df_filtered = self.df[self.df["algorithm"] == algorithm]

        if df_filtered.empty:
            LOGGER.warning("No results found for algorithm: %s", algorithm)
            return None

        # Group by seed size
        grouped = df_filtered.groupby("seed_size")["spread"].agg(["mean", "std"])

        fig, ax = plt.subplots(figsize=(10, 6))

        seed_sizes = grouped.index.tolist()
        means = grouped["mean"].values
        stds = grouped["std"].values

        ax.plot(seed_sizes, means, marker="o", linewidth=2, markersize=8, label=algorithm)
        ax.fill_between(seed_sizes, means - stds, means + stds, alpha=0.3)

        ax.set_xlabel("Seed Size (k)", fontweight="bold")
        ax.set_ylabel("Average Spread", fontweight="bold")
        ax.set_title(
            f"{algorithm} Performance Across Seed Sizes", fontweight="bold", fontsize=13
        )
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        output_path = self.output_dir / filename
        plt.savefig(output_path, bbox_inches="tight")
        plt.close()

        LOGGER.info("Seed size analysis plot saved to %s", output_path)
        return output_path

    def plot_spread_boxplot(
        self,
        seed_size: int = 50,
        filename: str = "spread_boxplot.png",
    ) -> Path:
        """
        Plot box plot showing spread variance across runs for each algorithm.

        Args:
            seed_size: Seed size to filter results (default: 50).
            filename: Output filename.

        Returns:
            Path to saved plot file.
        """
        LOGGER.info("Generating spread box plot (k=%d)", seed_size)

        # Filter results
        df_filtered = self.df[self.df["seed_size"] == seed_size]

        if df_filtered.empty:
            LOGGER.warning("No results found for k=%d", seed_size)
            return None

        fig, ax = plt.subplots(figsize=(10, 6))

        # Create box plot
        sns.boxplot(
            data=df_filtered,
            x="algorithm",
            y="spread",
            ax=ax,
            palette="Set2",
        )

        ax.set_xlabel("Algorithm", fontweight="bold")
        ax.set_ylabel("Spread Value", fontweight="bold")
        ax.set_title(
            f"Spread Distribution Across Runs (k={seed_size})",
            fontweight="bold",
            fontsize=13,
        )
        plt.xticks(rotation=45, ha="right")

        plt.tight_layout()
        output_path = self.output_dir / filename
        plt.savefig(output_path, bbox_inches="tight")
        plt.close()

        LOGGER.info("Box plot saved to %s", output_path)
        return output_path

    def plot_runtime_comparison(
        self,
        filename: str = "runtime_comparison.png",
        log_scale: bool = True,
    ) -> Path:
        """
        Plot runtime comparison across algorithms and seed sizes.

        Args:
            filename: Output filename.
            log_scale: Whether to use log scale for y-axis (default: True).

        Returns:
            Path to saved plot file.
        """
        LOGGER.info("Generating runtime comparison plot")

        if self.df.empty:
            LOGGER.warning("No results to plot")
            return None

        # Group by algorithm and seed size
        grouped = (
            self.df.groupby(["algorithm", "seed_size"])["runtime"]
            .agg(["mean", "std"])
            .reset_index()
        )

        fig, ax = plt.subplots(figsize=(12, 6))

        algorithms = grouped["algorithm"].unique()
        seed_sizes = sorted(grouped["seed_size"].unique())

        x = np.arange(len(seed_sizes))
        width = 0.15

        for i, algorithm in enumerate(algorithms):
            alg_data = grouped[grouped["algorithm"] == algorithm]
            means = [
                alg_data[alg_data["seed_size"] == k]["mean"].values[0]
                if not alg_data[alg_data["seed_size"] == k].empty
                else 0
                for k in seed_sizes
            ]
            stds = [
                alg_data[alg_data["seed_size"] == k]["std"].values[0]
                if not alg_data[alg_data["seed_size"] == k].empty
                else 0
                for k in seed_sizes
            ]

            offset = (i - len(algorithms) / 2) * width + width / 2
            ax.bar(
                x + offset,
                means,
                width,
                yerr=stds,
                label=algorithm,
                alpha=0.8,
            )

        ax.set_xlabel("Seed Size (k)", fontweight="bold")
        ax.set_ylabel("Runtime (seconds)", fontweight="bold")
        ax.set_title("Runtime Comparison Across Algorithms", fontweight="bold", fontsize=13)
        ax.set_xticks(x)
        ax.set_xticklabels(seed_sizes)
        ax.legend()
        if log_scale:
            ax.set_yscale("log")
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        output_path = self.output_dir / filename
        plt.savefig(output_path, bbox_inches="tight")
        plt.close()

        LOGGER.info("Runtime comparison plot saved to %s", output_path)
        return output_path

    def plot_spread_vs_seed_size(
        self,
        filename: str = "spread_vs_seed_size.png",
    ) -> Path:
        """
        Plot spread vs seed size trade-off for all algorithms.

        Args:
            filename: Output filename.

        Returns:
            Path to saved plot file.
        """
        LOGGER.info("Generating spread vs seed size plot")

        if self.df.empty:
            LOGGER.warning("No results to plot")
            return None

        # Group by algorithm and seed size
        grouped = (
            self.df.groupby(["algorithm", "seed_size"])["spread"]
            .agg(["mean", "std"])
            .reset_index()
        )

        fig, ax = plt.subplots(figsize=(10, 6))

        algorithms = grouped["algorithm"].unique()

        for algorithm in algorithms:
            alg_data = grouped[grouped["algorithm"] == algorithm]
            seed_sizes = alg_data["seed_size"].values
            means = alg_data["mean"].values
            stds = alg_data["std"].values

            ax.plot(seed_sizes, means, marker="o", label=algorithm, linewidth=2, markersize=6)
            ax.fill_between(seed_sizes, means - stds, means + stds, alpha=0.2)

        ax.set_xlabel("Seed Size (k)", fontweight="bold")
        ax.set_ylabel("Average Spread", fontweight="bold")
        ax.set_title(
            "Spread vs Seed Size Trade-off", fontweight="bold", fontsize=13
        )
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        output_path = self.output_dir / filename
        plt.savefig(output_path, bbox_inches="tight")
        plt.close()

        LOGGER.info("Spread vs seed size plot saved to %s", output_path)
        return output_path

    def plot_speedup_factors(
        self,
        baseline_algorithm: str = "Greedy_CELF",
        target_algorithm: str = "DHHO",
        filename: str = "speedup_factors.png",
    ) -> Path:
        """
        Plot speedup factors of target algorithm vs baseline.

        Args:
            baseline_algorithm: Baseline algorithm for comparison.
            target_algorithm: Algorithm to compute speedup for.
            filename: Output filename.

        Returns:
            Path to saved plot file.
        """
        LOGGER.info(
            "Generating speedup factors plot (%s vs %s)",
            target_algorithm,
            baseline_algorithm,
        )

        # Filter results
        baseline_df = self.df[self.df["algorithm"] == baseline_algorithm]
        target_df = self.df[self.df["algorithm"] == target_algorithm]

        if baseline_df.empty or target_df.empty:
            LOGGER.warning(
                "Missing data for speedup calculation: baseline=%s, target=%s",
                baseline_algorithm,
                target_algorithm,
            )
            return None

        # Group by seed size
        baseline_grouped = (
            baseline_df.groupby("seed_size")["runtime"].mean().to_dict()
        )
        target_grouped = target_df.groupby("seed_size")["runtime"].mean().to_dict()

        # Compute speedup
        seed_sizes = sorted(set(baseline_grouped.keys()) & set(target_grouped.keys()))
        speedups = [
            baseline_grouped[k] / target_grouped[k] if target_grouped[k] > 0 else 1
            for k in seed_sizes
        ]

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.bar(seed_sizes, speedups, alpha=0.7, color="steelblue")
        ax.axhline(y=1.0, color="red", linestyle="--", linewidth=1.5, label="No speedup")
        ax.set_xlabel("Seed Size (k)", fontweight="bold")
        ax.set_ylabel(f"Speedup Factor ({baseline_algorithm} / {target_algorithm})", fontweight="bold")
        ax.set_title(
            f"Speedup: {target_algorithm} vs {baseline_algorithm}",
            fontweight="bold",
            fontsize=13,
        )
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        output_path = self.output_dir / filename
        plt.savefig(output_path, bbox_inches="tight")
        plt.close()

        LOGGER.info("Speedup factors plot saved to %s", output_path)
        return output_path

    def plot_ssv_accuracy(
        self,
        filename: str = "ssv_accuracy.png",
    ) -> Path:
        """
        Plot SSV accuracy validation against Monte Carlo (if available).

        Note: This requires SSV validation data. If not available, this
        function will log a warning and return None.

        Args:
            filename: Output filename.

        Returns:
            Path to saved plot file, or None if data unavailable.
        """
        LOGGER.info("Generating SSV accuracy plot")

        # This would require additional data from SSV validation experiments
        # For now, we'll create a placeholder structure
        LOGGER.warning(
            "SSV accuracy plot requires validation data. "
            "Implement validation data collection separately."
        )
        return None

    def generate_all_plots(self) -> Dict[str, Path]:
        """
        Generate all standard plots.

        Returns:
            Dictionary mapping plot names to file paths.
        """
        LOGGER.info("Generating all standard plots")

        plots = {}

        # Find most common seed size for convergence comparison
        if not self.df.empty:
            common_seed_size = int(self.df["seed_size"].mode()[0]) if not self.df["seed_size"].mode().empty else 50
        else:
            common_seed_size = 50

        # Generate all plots
        try:
            plots["convergence"] = self.plot_convergence_comparison(seed_size=common_seed_size)
        except Exception as e:
            LOGGER.error("Error generating convergence plot: %s", e)

        try:
            plots["seed_size_analysis"] = self.plot_seed_size_analysis(algorithm="DHHO")
        except Exception as e:
            LOGGER.error("Error generating seed size analysis: %s", e)

        try:
            plots["boxplot"] = self.plot_spread_boxplot(seed_size=common_seed_size)
        except Exception as e:
            LOGGER.error("Error generating box plot: %s", e)

        try:
            plots["runtime"] = self.plot_runtime_comparison()
        except Exception as e:
            LOGGER.error("Error generating runtime plot: %s", e)

        try:
            plots["spread_vs_seed"] = self.plot_spread_vs_seed_size()
        except Exception as e:
            LOGGER.error("Error generating spread vs seed size plot: %s", e)

        try:
            plots["speedup"] = self.plot_speedup_factors()
        except Exception as e:
            LOGGER.error("Error generating speedup plot: %s", e)

        LOGGER.info("Generated %d plots", len([p for p in plots.values() if p is not None]))
        return {k: v for k, v in plots.items() if v is not None}


__all__ = [
    "VisualizationGenerator",
]





