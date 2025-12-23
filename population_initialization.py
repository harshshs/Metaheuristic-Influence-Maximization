"""
Phase 2: Population Initialization Strategies for DHHO Influence Maximization.

This module implements three initialization strategies for generating the initial
population of seed sets in the Discrete Harris Hawks Optimization algorithm:
1. Random Initialization: Randomly select k nodes for each individual
2. Degree-Based Initialization: Sort nodes by degree centrality, select top-k
3. Hybrid Initialization: Combine 50% random + 50% degree-based for diversity

The PopulationInitializer class encapsulates all initialization logic and ensures
valid seed sets (exactly k unique nodes per individual).
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import List, Optional

import networkx as nx

from data_preprocessing import PreprocessedGraph

LOGGER = logging.getLogger(__name__)


@dataclass
class PopulationInitializer:
    """Initializer for generating diverse initial populations of seed sets."""

    graph: nx.DiGraph
    population_size: int
    seed_size: int
    centrality: Optional[dict[str, dict[int, float]]] = None
    random_seed: Optional[int] = None

    def __post_init__(self) -> None:
        """Validate parameters and set up random number generator."""
        if self.population_size <= 0:
            raise ValueError("Population size must be positive.")
        if self.seed_size <= 0:
            raise ValueError("Seed size must be positive.")
        if self.seed_size > self.graph.number_of_nodes():
            raise ValueError(
                f"Seed size ({self.seed_size}) cannot exceed number of nodes "
                f"({self.graph.number_of_nodes()})."
            )
        self.rng = random.Random(self.random_seed)
        self.nodes = list(self.graph.nodes())

    @classmethod
    def from_preprocessed(
        cls,
        preprocessed: PreprocessedGraph,
        population_size: int,
        seed_size: int,
        random_seed: Optional[int] = None,
    ) -> "PopulationInitializer":
        """
        Create initializer from preprocessed graph data.

        Args:
            preprocessed: PreprocessedGraph containing graph and centrality metrics.
            population_size: Number of individuals in the population (N=30).
            seed_size: Number of seeds per individual (k).
            random_seed: Optional seed for random number generator.

        Returns:
            Configured PopulationInitializer instance.
        """
        return cls(
            graph=preprocessed.graph,
            population_size=population_size,
            seed_size=seed_size,
            centrality=preprocessed.centrality,
            random_seed=random_seed,
        )

    def random_initialization(self) -> List[List[int]]:
        """
        Generate population using random node selection.

        Each individual is created by randomly sampling k unique nodes from the
        graph without replacement.

        Returns:
            List of seed sets, where each seed set is a list of k node IDs.
        """
        LOGGER.info(
            "Generating %d individuals with random initialization (k=%d)",
            self.population_size,
            self.seed_size,
        )
        population: List[List[int]] = []
        for _ in range(self.population_size):
            individual = self.rng.sample(self.nodes, self.seed_size)
            population.append(sorted(individual))
        return population

    def degree_based_initialization(self, use_cache: bool = True) -> List[List[int]]:
        """
        Generate population using degree centrality-based selection.

        Nodes are sorted by degree centrality (descending). The first individual
        selects the top-k nodes. Subsequent individuals use a sliding window or
        select from a diverse subset to maintain population diversity.

        Args:
            use_cache: If True, use cached centrality scores if available.

        Returns:
            List of seed sets, where each seed set is a list of k node IDs.
        """
        LOGGER.info(
            "Generating %d individuals with degree-based initialization (k=%d)",
            self.population_size,
            self.seed_size,
        )

        # Get degree centrality scores
        if self.centrality and "degree" in self.centrality and use_cache:
            degree_centrality = self.centrality["degree"]
        else:
            LOGGER.info("Computing degree centrality on-the-fly...")
            degree_centrality = nx.degree_centrality(self.graph)

        # Sort nodes by degree centrality (descending)
        sorted_nodes = sorted(
            self.nodes, key=lambda n: degree_centrality.get(n, 0.0), reverse=True
        )

        population: List[List[int]] = []
        num_available = len(sorted_nodes)

        for i in range(self.population_size):
            # Use a sliding window approach for diversity
            # Each individual selects k nodes starting from a different offset
            start_idx = (i * self.seed_size) % max(1, num_available - self.seed_size)
            individual = sorted_nodes[start_idx : start_idx + self.seed_size]

            # If we need more nodes, wrap around or add random lower-degree nodes
            if len(individual) < self.seed_size:
                remaining = self.seed_size - len(individual)
                # Add from the end of the sorted list (lower-degree nodes)
                additional = sorted_nodes[-remaining:]
                individual.extend(additional)
                individual = list(set(individual))  # Remove duplicates
                # If still not enough, add random nodes
                while len(individual) < self.seed_size:
                    candidate = self.rng.choice(self.nodes)
                    if candidate not in individual:
                        individual.append(candidate)

            population.append(sorted(individual[: self.seed_size]))

        return population

    def hybrid_initialization(
        self, random_ratio: float = 0.5, use_cache: bool = True
    ) -> List[List[int]]:
        """
        Generate population using hybrid random + degree-based selection.

        Combines random and degree-based initialization for diversity. The
        population is split: (random_ratio * N) individuals use random
        initialization, and the remainder use degree-based initialization.

        Args:
            random_ratio: Fraction of population to initialize randomly (default: 0.5).
            use_cache: If True, use cached centrality scores if available.

        Returns:
            List of seed sets, where each seed set is a list of k node IDs.
        """
        LOGGER.info(
            "Generating %d individuals with hybrid initialization "
            "(random_ratio=%.2f, k=%d)",
            self.population_size,
            random_ratio,
            self.seed_size,
        )

        num_random = int(self.population_size * random_ratio)
        num_degree_based = self.population_size - num_random

        population: List[List[int]] = []

        # Random initialization subset
        if num_random > 0:
            random_pop = self.random_initialization()
            population.extend(random_pop[:num_random])

        # Degree-based initialization subset
        if num_degree_based > 0:
            # Temporarily adjust population_size for degree_based_initialization
            original_size = self.population_size
            self.population_size = num_degree_based
            degree_pop = self.degree_based_initialization(use_cache=use_cache)
            self.population_size = original_size  # Restore
            population.extend(degree_pop)

        # Shuffle to mix random and degree-based individuals
        self.rng.shuffle(population)

        return population

    def initialize(
        self, strategy: str = "hybrid", **kwargs
    ) -> List[List[int]]:
        """
        Initialize population using the specified strategy.

        Args:
            strategy: Initialization strategy: 'random', 'degree', or 'hybrid'.
            **kwargs: Additional arguments passed to the specific initialization method
                (e.g., random_ratio for hybrid strategy).

        Returns:
            List of seed sets, where each seed set is a list of k node IDs.

        Raises:
            ValueError: If strategy is not recognized.
        """
        strategy = strategy.lower().strip()

        if strategy == "random":
            return self.random_initialization()
        elif strategy == "degree" or strategy == "degree_based":
            return self.degree_based_initialization(**kwargs)
        elif strategy == "hybrid":
            return self.hybrid_initialization(**kwargs)
        else:
            raise ValueError(
                f"Unknown initialization strategy: {strategy}. "
                "Supported strategies: 'random', 'degree', 'hybrid'."
            )


def create_initial_population(
    preprocessed: PreprocessedGraph,
    population_size: int,
    seed_size: int,
    strategy: str = "hybrid",
    random_seed: Optional[int] = None,
    **kwargs,
) -> List[List[int]]:
    """
    Convenience function to create initial population from preprocessed graph.

    Args:
        preprocessed: PreprocessedGraph containing graph and centrality metrics.
        population_size: Number of individuals in the population (N=30).
        seed_size: Number of seeds per individual (k).
        strategy: Initialization strategy: 'random', 'degree', or 'hybrid'.
        random_seed: Optional seed for random number generator.
        **kwargs: Additional arguments for the initialization method.

    Returns:
        List of seed sets, where each seed set is a list of k node IDs.
    """
    initializer = PopulationInitializer.from_preprocessed(
        preprocessed, population_size, seed_size, random_seed=random_seed
    )
    return initializer.initialize(strategy=strategy, **kwargs)


__all__ = [
    "PopulationInitializer",
    "create_initial_population",
]





