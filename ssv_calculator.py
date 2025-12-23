"""
Phase 3: Six-Degree Spread Value (SSV) Calculator for DHHO Influence Maximization.

This module implements efficient spread estimation using depth-limited BFS instead
of full Monte Carlo simulation. The SSV calculator performs BFS up to a specified
maximum depth (default: 6 hops) to count activated nodes.

For the Independent Cascade (IC) model, each edge activation is probabilistic.
For the Linear Threshold (LT) model, nodes activate when their threshold is exceeded.

The SSV calculator provides a fast approximation of influence spread that is
suitable for fitness evaluation in the DHHO algorithm, while supporting periodic
validation with Monte Carlo simulations.
"""

from __future__ import annotations

import logging
import random
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Sequence, Set, Tuple

import networkx as nx

from data_preprocessing import PreprocessedGraph

LOGGER = logging.getLogger(__name__)


class DiffusionModel(Enum):
    """Diffusion model types supported by SSV calculator."""

    INDEPENDENT_CASCADE = "IC"
    LINEAR_THRESHOLD = "LT"


@dataclass
class SSVCalculator:
    """
    Calculator for Six-Degree Spread Value using depth-limited BFS.

    The SSV provides a fast approximation of influence spread by limiting
    propagation to a fixed maximum depth (default: 6 hops). This is much
    faster than full Monte Carlo simulation while still providing reasonable
    accuracy for optimization purposes.
    """

    graph: nx.DiGraph
    model: DiffusionModel
    max_depth: int = 6
    propagation_prob: float = 0.01
    random_seed: Optional[int] = None

    def __post_init__(self) -> None:
        """Initialize random number generator and cache neighborhood structures."""
        self.rng = random.Random(self.random_seed)
        # Cache neighborhood structures for efficiency
        if not hasattr(self.graph.graph, "out_neighbors"):
            self._cache_neighborhoods()

    def _cache_neighborhoods(self) -> None:
        """Cache out-neighbors for efficient access during BFS."""
        self.graph.graph["out_neighbors"] = {
            node: list(self.graph.successors(node)) for node in self.graph.nodes
        }

    @classmethod
    def from_preprocessed(
        cls,
        preprocessed: PreprocessedGraph,
        model: DiffusionModel,
        max_depth: int = 6,
        propagation_prob: float = 0.01,
        random_seed: Optional[int] = None,
    ) -> "SSVCalculator":
        """
        Create SSV calculator from preprocessed graph.

        Args:
            preprocessed: PreprocessedGraph containing graph and metadata.
            model: Diffusion model (IC or LT).
            max_depth: Maximum BFS depth (default: 6).
            propagation_prob: Activation probability for IC model (default: 0.01).
            random_seed: Optional seed for random number generator.

        Returns:
            Configured SSVCalculator instance.
        """
        return cls(
            graph=preprocessed.graph,
            model=model,
            max_depth=max_depth,
            propagation_prob=propagation_prob,
            random_seed=random_seed,
        )

    def calculate_ssv(
        self,
        seeds: Sequence[int],
        deterministic: bool = False,
    ) -> Tuple[int, Set[int]]:
        """
        Calculate Six-Degree Spread Value using depth-limited BFS.

        Args:
            seeds: List of seed node IDs.
            deterministic: If True, use fixed thresholds/probabilities for IC/LT
                models. If False, use random values (default: False).

        Returns:
            Tuple of (spread_value, activated_nodes_set) where spread_value is
            the total number of activated nodes and activated_nodes_set contains
            all activated node IDs.
        """
        if not seeds:
            return 0, set()

        # Initialize activation state
        active: Set[int] = set(seeds)
        queue: deque[Tuple[int, int]] = deque()  # (node, depth)

        # Add all seeds to queue at depth 0
        for seed in seeds:
            if seed in self.graph:
                queue.append((seed, 0))

        # For LT model, precompute thresholds if deterministic
        thresholds: dict[int, float] = {}
        if self.model == DiffusionModel.LINEAR_THRESHOLD:
            for node in self.graph.nodes:
                if deterministic:
                    # Use a deterministic hash-based threshold
                    thresholds[node] = (hash(node) % 1000) / 1000.0
                else:
                    thresholds[node] = self.rng.random()

        # Perform BFS up to max_depth
        while queue:
            current, depth = queue.popleft()

            if depth >= self.max_depth:
                continue

            # Get neighbors (cached if available)
            if hasattr(self.graph.graph, "out_neighbors"):
                neighbors = self.graph.graph["out_neighbors"].get(current, [])
            else:
                neighbors = list(self.graph.successors(current))

            for neighbor in neighbors:
                if neighbor in active:
                    continue

                activated = False

                if self.model == DiffusionModel.INDEPENDENT_CASCADE:
                    # IC: probabilistic edge activation
                    edge_weight = self.graph[current][neighbor].get("weight", self.propagation_prob)
                    if deterministic:
                        # Deterministic: activate if weight > 0.5 (or use hash)
                        activated = (hash((current, neighbor)) % 1000) / 1000.0 < edge_weight
                    else:
                        activated = self.rng.random() < edge_weight

                elif self.model == DiffusionModel.LINEAR_THRESHOLD:
                    # LT: activate if sum of active neighbors' influence >= threshold
                    if neighbor not in thresholds:
                        thresholds[neighbor] = (
                            (hash(neighbor) % 1000) / 1000.0 if deterministic else self.rng.random()
                        )

                    # Calculate total influence from active neighbors
                    influence = 0.0
                    for pred in self.graph.predecessors(neighbor):
                        if pred in active:
                            weight = self.graph[pred][neighbor].get("weight", 0.0)
                            influence += weight

                    activated = influence >= thresholds[neighbor]

                if activated:
                    active.add(neighbor)
                    queue.append((neighbor, depth + 1))

        return len(active), active

    def calculate_with_validation(
        self,
        seeds: Sequence[int],
        mc_simulations: int = 200,
        deterministic_ssv: bool = False,
    ) -> Tuple[int, float, float]:
        """
        Calculate SSV and validate with Monte Carlo simulation.

        Args:
            seeds: List of seed node IDs.
            mc_simulations: Number of Monte Carlo simulations for validation (default: 200).
            deterministic_ssv: If True, use deterministic SSV calculation.

        Returns:
            Tuple of (ssv_value, mc_average, relative_error) where:
            - ssv_value: SSV estimate
            - mc_average: Monte Carlo average
            - relative_error: (ssv_value - mc_average) / mc_average
        """
        ssv_value, _ = self.calculate_ssv(seeds, deterministic=deterministic_ssv)

        # Monte Carlo validation
        mc_values: List[int] = []
        for _ in range(mc_simulations):
            mc_value, _ = self.calculate_ssv(seeds, deterministic=False)
            mc_values.append(mc_value)

        mc_average = sum(mc_values) / len(mc_values)
        relative_error = abs(ssv_value - mc_average) / mc_average if mc_average > 0 else 0.0

        return ssv_value, mc_average, relative_error

    def batch_calculate(
        self,
        seed_sets: Sequence[Sequence[int]],
        deterministic: bool = False,
    ) -> List[int]:
        """
        Calculate SSV for multiple seed sets efficiently.

        Args:
            seed_sets: List of seed sets, each a list of node IDs.
            deterministic: If True, use deterministic calculations.

        Returns:
            List of SSV values corresponding to each seed set.
        """
        results: List[int] = []
        for seeds in seed_sets:
            ssv_value, _ = self.calculate_ssv(seeds, deterministic=deterministic)
            results.append(ssv_value)
        return results


def create_ssv_calculator(
    preprocessed: PreprocessedGraph,
    model: str,
    max_depth: int = 6,
    propagation_prob: float = 0.01,
    random_seed: Optional[int] = None,
) -> SSVCalculator:
    """
    Convenience function to create SSV calculator.

    Args:
        preprocessed: PreprocessedGraph containing graph and metadata.
        model: Diffusion model name: 'IC' or 'LT'.
        max_depth: Maximum BFS depth (default: 6).
        propagation_prob: Activation probability for IC model (default: 0.01).
        random_seed: Optional seed for random number generator.

    Returns:
        Configured SSVCalculator instance.

    Raises:
        ValueError: If model is not recognized.
    """
    model_upper = model.upper().strip()
    if model_upper == "IC":
        diffusion_model = DiffusionModel.INDEPENDENT_CASCADE
    elif model_upper == "LT":
        diffusion_model = DiffusionModel.LINEAR_THRESHOLD
    else:
        raise ValueError(f"Unknown diffusion model: {model}. Supported: IC, LT")

    return SSVCalculator.from_preprocessed(
        preprocessed,
        model=diffusion_model,
        max_depth=max_depth,
        propagation_prob=propagation_prob,
        random_seed=random_seed,
    )


__all__ = [
    "SSVCalculator",
    "DiffusionModel",
    "create_ssv_calculator",
]





