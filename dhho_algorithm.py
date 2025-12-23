"""
Phase 4: Discrete Harris Hawks Optimization (DHHO) Algorithm for Influence Maximization.

This module implements the main DHHO algorithm with:
- Binary encoding: binary vector of length |V| with exactly k ones (seed nodes)
- Initialization: Random initialization (as per base HHO paper)
- Exploration Rate: E = 2E₀(1 - t/T) formula from HHO paper
- Exploration Phase (E > 0.5): Lévy flight-inspired bit flips
- Exploitation Phase (E <= 0.5): Soft siege and hard siege strategies
- Constraint repair: ensure exactly k seeds per solution
- Fitness evaluation: use SSV for primary evaluation
- Elitism: preserve best solution across iterations

Note: Degree-based and hybrid initialization strategies are available as optional
comparators but are not part of the base HHO paper methodology.

The DHHO algorithm optimizes seed set selection for maximum influence spread
using the SSV calculator for fast fitness evaluation.
"""

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Sequence, Set, Tuple

import numpy as np

from data_preprocessing import PreprocessedGraph
from population_initialization import PopulationInitializer
from ssv_calculator import SSVCalculator, DiffusionModel

LOGGER = logging.getLogger(__name__)


class ExplorationStrategy(Enum):
    """Exploration strategies for DHHO."""

    LEVY_FLIGHT = "levy_flight"
    RANDOM_WALK = "random_walk"


@dataclass
class DHHOSolution:
    """Represents a single solution (seed set) in the DHHO algorithm."""

    seeds: Set[int]
    fitness: float = 0.0

    def __post_init__(self) -> None:
        """Ensure seeds is a set."""
        if isinstance(self.seeds, list):
            self.seeds = set(self.seeds)

    def to_binary(self, num_nodes: int, node_to_index: dict[int, int]) -> np.ndarray:
        """Convert seed set to binary vector representation."""
        binary = np.zeros(num_nodes, dtype=int)
        for seed in self.seeds:
            if seed in node_to_index:
                binary[node_to_index[seed]] = 1
        return binary

    @classmethod
    def from_binary(
        cls,
        binary: np.ndarray,
        index_to_node: dict[int, int],
        fitness: float = 0.0,
    ) -> "DHHOSolution":
        """Create solution from binary vector representation."""
        seeds = {index_to_node[i] for i in range(len(binary)) if binary[i] == 1}
        return cls(seeds=seeds, fitness=fitness)

    def copy(self) -> "DHHOSolution":
        """Create a deep copy of this solution."""
        return DHHOSolution(seeds=self.seeds.copy(), fitness=self.fitness)


@dataclass
class DHHOParameters:
    """Parameters for the DHHO algorithm."""

    population_size: int = 30
    max_iterations: int = 200
    seed_size: int = 50
    levy_exponent: float = 1.5  # Beta parameter for Lévy flight
    initial_exploration_rate: float = 1.0  # E₀ parameter (initial energy, typically 1.0)
    bit_flip_rate: float = 0.1  # Probability of flipping a bit
    repair_rate: float = 0.5  # Probability of repair during exploration
    random_seed: Optional[int] = None


@dataclass
class DHHOOptimizer:
    """
    Discrete Harris Hawks Optimization algorithm for influence maximization.

    The DHHO algorithm optimizes seed set selection using a discrete binary
    encoding where exactly k nodes are selected as seeds. The algorithm uses
    Lévy flight-inspired exploration and siege-based exploitation strategies.
    """

    graph: PreprocessedGraph
    calculator: SSVCalculator
    parameters: DHHOParameters
    initializer: Optional[PopulationInitializer] = None
    random_seed: Optional[int] = None

    # Internal state
    population: List[DHHOSolution] = field(default_factory=list)
    best_solution: Optional[DHHOSolution] = None
    fitness_history: List[float] = field(default_factory=list)
    node_list: List[int] = field(default_factory=list)
    node_to_index: dict[int, int] = field(default_factory=dict)
    index_to_node: dict[int, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Initialize optimizer with graph and calculator."""
        self.rng = random.Random(self.random_seed or self.parameters.random_seed)
        self.node_list = list(self.graph.graph.nodes())
        self.num_nodes = len(self.node_list)

        # Create node mapping
        self.node_to_index = {node: i for i, node in enumerate(self.node_list)}
        self.index_to_node = {i: node for i, node in enumerate(self.node_list)}

        # Initialize population initializer if not provided
        if self.initializer is None:
            self.initializer = PopulationInitializer.from_preprocessed(
                self.graph,
                population_size=self.parameters.population_size,
                seed_size=self.parameters.seed_size,
                random_seed=self.random_seed or self.parameters.random_seed,
            )

    def evaluate_fitness(self, seeds: Set[int]) -> float:
        """
        Evaluate fitness of a seed set using SSV calculator.

        Args:
            seeds: Set of seed node IDs.

        Returns:
            SSV value (influence spread estimate).
        """
        seed_list = list(seeds)
        ssv_value, _ = self.calculator.calculate_ssv(seed_list, deterministic=False)
        return float(ssv_value)

    def repair_constraint(self, solution: DHHOSolution) -> DHHOSolution:
        """
        Repair solution to ensure exactly k seeds.

        If >k active: randomly deactivate lowest-impact nodes.
        If <k active: randomly activate highest-degree nodes.

        Args:
            solution: Solution to repair.

        Returns:
            Repaired solution with exactly k seeds.
        """
        current_seeds = solution.seeds.copy()
        target_size = self.parameters.seed_size

        if len(current_seeds) == target_size:
            return solution

        # If too many seeds, remove excess (prefer lower degree nodes)
        if len(current_seeds) > target_size:
            excess = len(current_seeds) - target_size
            # Get degree centrality for removal preference
            degree_centrality = self.graph.centrality.get("degree", {})
            seeds_with_degree = [
                (seed, degree_centrality.get(seed, 0.0)) for seed in current_seeds
            ]
            seeds_with_degree.sort(key=lambda x: x[1])  # Sort by degree (ascending)

            # Remove lowest-degree nodes
            to_remove = {seed for seed, _ in seeds_with_degree[:excess]}
            current_seeds -= to_remove

        # If too few seeds, add more (prefer higher degree nodes)
        if len(current_seeds) < target_size:
            needed = target_size - len(current_seeds)
            available_nodes = set(self.node_list) - current_seeds

            if available_nodes:
                # Get degree centrality for addition preference
                degree_centrality = self.graph.centrality.get("degree", {})
                candidates_with_degree = [
                    (node, degree_centrality.get(node, 0.0)) for node in available_nodes
                ]
                candidates_with_degree.sort(
                    key=lambda x: x[1], reverse=True
                )  # Sort by degree (descending)

                # Add highest-degree nodes
                to_add = {node for node, _ in candidates_with_degree[:needed]}
                current_seeds |= to_add

        # Re-evaluate fitness
        fitness = self.evaluate_fitness(current_seeds)
        return DHHOSolution(seeds=current_seeds, fitness=fitness)

    def levy_flight_step(self, size: int) -> int:
        """
        Generate Lévy flight step size.

        Args:
            size: Maximum step size.

        Returns:
            Step size sampled from Lévy distribution.
        """
        beta = self.parameters.levy_exponent
        # Simplified Lévy flight using power law distribution
        u = self.rng.random()
        step = int(size * (u ** (-1.0 / beta)))
        return min(step, size)

    def exploration_phase(
        self, solution: DHHOSolution, exploration_rate: float
    ) -> DHHOSolution:
        """
        Exploration phase: use Lévy flight-inspired bit flips.

        Args:
            solution: Current solution to explore from.
            exploration_rate: Current exploration rate E.

        Returns:
            New solution after exploration.
        """
        current_seeds = solution.seeds.copy()
        num_flips = max(1, int(self.parameters.bit_flip_rate * len(current_seeds)))

        # Randomly select nodes to flip
        for _ in range(num_flips):
            if self.rng.random() < 0.5:
                # Deactivate a random seed
                if current_seeds:
                    to_remove = self.rng.choice(list(current_seeds))
                    current_seeds.remove(to_remove)
            else:
                # Activate a random non-seed node
                available = set(self.node_list) - current_seeds
                if available:
                    to_add = self.rng.choice(list(available))
                    current_seeds.add(to_add)

        # Apply Lévy flight-inspired additional flips
        if exploration_rate > 0.7:
            levy_flips = self.levy_flight_step(min(num_flips, len(current_seeds)))
            for _ in range(levy_flips):
                if current_seeds and self.rng.random() < 0.5:
                    to_remove = self.rng.choice(list(current_seeds))
                    current_seeds.remove(to_remove)
                available = set(self.node_list) - current_seeds
                if available:
                    to_add = self.rng.choice(list(available))
                    current_seeds.add(to_add)

        # Repair if needed
        if self.rng.random() < self.parameters.repair_rate:
            new_solution = DHHOSolution(seeds=current_seeds)
            return self.repair_constraint(new_solution)

        # Repair always to ensure exactly k seeds
        new_solution = DHHOSolution(seeds=current_seeds)
        return self.repair_constraint(new_solution)

    def soft_siege(self, solution: DHHOSolution, best: DHHOSolution) -> DHHOSolution:
        """
        Soft siege: gradually move toward best solution.

        Args:
            solution: Current solution.
            best: Best solution found so far.

        Returns:
            New solution after soft siege.
        """
        current_seeds = solution.seeds.copy()
        best_seeds = best.seeds.copy()

        # Find common seeds
        common = current_seeds & best_seeds
        # Find seeds only in current (to potentially remove)
        current_only = current_seeds - best_seeds
        # Find seeds only in best (to potentially add)
        best_only = best_seeds - current_seeds

        # With some probability, swap non-common seeds
        if current_only and best_only:
            if self.rng.random() < 0.5:
                to_remove = self.rng.choice(list(current_only))
                to_add = self.rng.choice(list(best_only))
                current_seeds.remove(to_remove)
                current_seeds.add(to_add)

        # Repair to ensure exactly k seeds
        new_solution = DHHOSolution(seeds=current_seeds)
        return self.repair_constraint(new_solution)

    def hard_siege(self, solution: DHHOSolution, best: DHHOSolution) -> DHHOSolution:
        """
        Hard siege: aggressively move toward best solution.

        Args:
            solution: Current solution.
            best: Best solution found so far.

        Returns:
            New solution after hard siege.
        """
        current_seeds = solution.seeds.copy()
        best_seeds = best.seeds.copy()

        # More aggressive approach: replace more non-common seeds
        current_only = current_seeds - best_seeds
        best_only = best_seeds - current_seeds

        # Replace up to half of non-common seeds
        num_replacements = max(1, min(len(current_only), len(best_only)) // 2)
        to_remove = list(current_only)[:num_replacements]
        to_add = list(best_only)[:num_replacements]

        for node in to_remove:
            current_seeds.discard(node)
        for node in to_add:
            current_seeds.add(node)

        # Repair to ensure exactly k seeds
        new_solution = DHHOSolution(seeds=current_seeds)
        return self.repair_constraint(new_solution)

    def exploitation_phase(
        self, solution: DHHOSolution, best: DHHOSolution, exploration_rate: float
    ) -> DHHOSolution:
        """
        Exploitation phase: use soft or hard siege strategies.

        Within exploitation phase (E <= 0.5):
        - Soft siege: when E > 0.25 (gradual movement toward best)
        - Hard siege: when E <= 0.25 (aggressive movement toward best)

        Args:
            solution: Current solution.
            best: Best solution found so far.
            exploration_rate: Current exploration rate E. 

        Returns:
            New solution after exploitation.
        """
        # Within exploitation (E <= 0.5), soft siege when E > 0.25, hard when E <= 0.25
        if exploration_rate > 0.25:
            # Soft siege (gradual movement toward best)
            return self.soft_siege(solution, best)
        else:
            # Hard siege (aggressive movement toward best)
            return self.hard_siege(solution, best)

    def optimize(
        self,
        initial_population: Optional[List[List[int]]] = None,
        strategy: str = "random",
    ) -> Tuple[DHHOSolution, List[float]]:
        """
        Run DHHO optimization algorithm.

        Args:
            initial_population: Optional initial population. If None, uses initializer.
            strategy: Initialization strategy if generating population.
                - "random": Random initialization (default, as per HHO paper)
                - "degree": Degree-based initialization (our addition, for comparison)
                - "hybrid": Hybrid initialization (our addition, for comparison)

        Returns:
            Tuple of (best_solution, fitness_history) where fitness_history contains
            the best fitness value at each iteration.
        """
        LOGGER.info(
            "Starting DHHO optimization (N=%d, T=%d, k=%d)",
            self.parameters.population_size,
            self.parameters.max_iterations,
            self.parameters.seed_size,
        )

        # Initialize population
        if initial_population is None:
            initial_population = self.initializer.initialize(strategy=strategy)

        # Convert to DHHOSolution objects and evaluate fitness
        self.population = []
        for seeds in initial_population:
            seed_set = set(seeds)
            fitness = self.evaluate_fitness(seed_set)
            solution = DHHOSolution(seeds=seed_set, fitness=fitness)
            self.population.append(solution)

        # Initialize best solution
        self.best_solution = max(self.population, key=lambda s: s.fitness).copy()
        self.fitness_history = [self.best_solution.fitness]

        # Main optimization loop
        # E = 2E₀(1 - t/T) formula from HHO paper
        E0 = self.parameters.initial_exploration_rate  # Typically 1.0

        for iteration in range(self.parameters.max_iterations):
            # Update exploration rate according to paper formula: E = 2E₀(1 - t/T)
            # where E₀ is initial energy, t is current iteration, T is max iterations
            exploration_rate = 2 * E0 * (1 - iteration / self.parameters.max_iterations)

            # Update each solution in the population
            new_population = []
            for solution in self.population:
                # Paper: Exploration when E > 0.5, Exploitation when E <= 0.5
                if exploration_rate > 0.5:
                    # Exploration phase
                    new_solution = self.exploration_phase(solution, exploration_rate)
                else:
                    # Exploitation phase
                    new_solution = self.exploitation_phase(
                        solution, self.best_solution, exploration_rate
                    )

                # Evaluate fitness
                new_solution.fitness = self.evaluate_fitness(new_solution.seeds)
                new_population.append(new_solution)

            # Update population
            self.population = new_population

            # Update best solution (elitism)
            iteration_best = max(self.population, key=lambda s: s.fitness)
            if iteration_best.fitness > self.best_solution.fitness:
                self.best_solution = iteration_best.copy()

            self.fitness_history.append(self.best_solution.fitness)

            # Logging
            if (iteration + 1) % 20 == 0 or iteration == 0:
                LOGGER.info(
                    "Iteration %d/%d: Best fitness = %.2f (E = %.4f)",
                    iteration + 1,
                    self.parameters.max_iterations,
                    self.best_solution.fitness,
                    exploration_rate,
                )

        LOGGER.info(
            "DHHO optimization completed. Final best fitness = %.2f",
            self.best_solution.fitness,
        )

        return self.best_solution, self.fitness_history


def create_dhho_optimizer(
    preprocessed: PreprocessedGraph,
    calculator: SSVCalculator,
    population_size: int = 30,
    max_iterations: int = 200,
    seed_size: int = 50,
    random_seed: Optional[int] = None,
    **kwargs,
) -> DHHOOptimizer:
    """
    Convenience function to create DHHO optimizer.

    Args:
        preprocessed: PreprocessedGraph containing graph and metadata.
        calculator: SSVCalculator for fitness evaluation.
        population_size: Number of individuals in population (N=30).
        max_iterations: Maximum number of iterations (T=200).
        seed_size: Number of seeds per individual (k=50).
        random_seed: Optional seed for random number generator.
        **kwargs: Additional parameters for DHHOParameters.

    Returns:
        Configured DHHOOptimizer instance.
    """
    parameters = DHHOParameters(
        population_size=population_size,
        max_iterations=max_iterations,
        seed_size=seed_size,
        random_seed=random_seed,
        **kwargs,
    )

    return DHHOOptimizer(
        graph=preprocessed,
        calculator=calculator,
        parameters=parameters,
        random_seed=random_seed,
    )


__all__ = [
    "DHHOOptimizer",
    "DHHOSolution",
    "DHHOParameters",
    "create_dhho_optimizer",
]
