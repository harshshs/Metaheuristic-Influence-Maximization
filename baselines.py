"""
Phase 5: Baseline Algorithms for Influence Maximization.

This module implements baseline algorithms for comparison with DHHO:
1. Greedy (CELF): Cost-Effective Lazy Forward selection
2. Degree Heuristic: Select top-k nodes by degree centrality
3. Particle Swarm Optimization (PSO): Binary PSO for seed selection
4. Cuckoo Search Optimization (CSO): Lévy flights and elitism

These algorithms serve as benchmarks to evaluate the performance of the
DHHO algorithm for influence maximization.
"""

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Set, Tuple

import numpy as np

from data_preprocessing import PreprocessedGraph
from ssv_calculator import SSVCalculator

LOGGER = logging.getLogger(__name__)


@dataclass
class GreedyCELF:
    """
    Greedy algorithm with Cost-Effective Lazy Forward (CELF) optimization.

    CELF exploits submodularity to reduce the number of marginal gain
    evaluations by maintaining a priority queue and updating only when necessary.
    """

    graph: PreprocessedGraph
    calculator: SSVCalculator
    seed_size: int
    random_seed: Optional[int] = None

    def __post_init__(self) -> None:
        """Initialize random number generator."""
        self.rng = random.Random(self.random_seed)

    def select_seeds(self) -> Tuple[List[int], float]:
        """
        Select seed nodes using greedy CELF algorithm.

        Returns:
            Tuple of (selected_seeds, spread_value) where selected_seeds is the
            list of k seed node IDs and spread_value is the final influence spread.
        """
        LOGGER.info("Running Greedy CELF algorithm (k=%d)", self.seed_size)

        selected: List[int] = []
        candidates = set(self.graph.graph.nodes())
        current_spread = 0.0

        # Priority queue: (marginal_gain, node, last_iteration)
        # We use a list sorted by marginal gain
        queue: List[Tuple[float, int, int]] = []

        iteration = 0

        while len(selected) < self.seed_size and candidates:
            iteration += 1

            # If queue is empty or needs refresh, compute marginal gains
            if not queue:
                for node in candidates:
                    candidate_seeds = selected + [node]
                    spread = self.calculator.calculate_ssv(candidate_seeds, deterministic=False)[0]
                    marginal_gain = spread - current_spread
                    queue.append((marginal_gain, node, iteration))

                queue.sort(reverse=True, key=lambda x: x[0])

            # Get best candidate
            if not queue:
                break

            # CELF optimization: if top candidate's last iteration matches current,
            # we can use it directly; otherwise, recompute
            while queue:
                marginal_gain, best_node, last_iter = queue.pop(0)

                # Skip if node is no longer a candidate
                if best_node not in candidates:
                    continue

                if last_iter == iteration:
                    # This is up-to-date, use it
                    selected.append(best_node)
                    candidates.discard(best_node)
                    current_spread = current_spread + marginal_gain

                    # Recompute remaining candidates with updated spread
                    # Optimize: only recompute if marginal gain might have changed significantly
                    if len(selected) < self.seed_size:
                        new_queue = []
                        for marginal_gain_old, node, _ in queue:
                            if node in candidates:
                                candidate_seeds = selected + [node]
                                spread = self.calculator.calculate_ssv(candidate_seeds, deterministic=False)[0]
                                marginal_gain_new = spread - current_spread
                                new_queue.append((marginal_gain_new, node, iteration))

                        queue = sorted(new_queue, reverse=True, key=lambda x: x[0])

                    break
                else:
                    # Recompute for this node
                    if best_node in candidates:
                        candidate_seeds = selected + [best_node]
                        spread = self.calculator.calculate_ssv(candidate_seeds, deterministic=False)[0]
                        marginal_gain_new = spread - current_spread
                        queue.append((marginal_gain_new, best_node, iteration))
                        queue.sort(reverse=True, key=lambda x: x[0])

            if (iteration % 5 == 0) or (len(selected) == self.seed_size):
                LOGGER.info("  Selected %d/%d seeds, current spread = %.2f", len(selected), self.seed_size, current_spread)

        # Final evaluation
        final_spread = self.calculator.calculate_ssv(selected, deterministic=False)[0]
        LOGGER.info("Greedy CELF completed. Final spread = %.2f", final_spread)

        return selected, float(final_spread)


@dataclass
class DegreeHeuristic:
    """
    Simple degree-based heuristic: select top-k nodes by degree centrality.

    This heuristic serves as a fast baseline but typically performs worse than
    optimization-based approaches due to ignoring influence propagation effects.
    """

    graph: PreprocessedGraph
    seed_size: int

    def select_seeds(self) -> Tuple[List[int], float]:
        """
        Select seed nodes using degree heuristic.

        Returns:
            Tuple of (selected_seeds, spread_value) where selected_seeds is the
            list of k seed node IDs sorted by degree centrality and spread_value
            is the final influence spread estimate.
        """
        LOGGER.info("Running Degree Heuristic (k=%d)", self.seed_size)

        # Get degree centrality scores
        degree_centrality = self.graph.centrality.get("degree", {})
        if not degree_centrality:
            LOGGER.warning("Degree centrality not cached, computing on-the-fly...")
            import networkx as nx
            degree_centrality = nx.degree_centrality(self.graph.graph)

        # Sort nodes by degree centrality (descending)
        nodes_with_degree = [
            (node, degree_centrality.get(node, 0.0))
            for node in self.graph.graph.nodes()
        ]
        nodes_with_degree.sort(key=lambda x: x[1], reverse=True)

        # Select top-k nodes
        selected = [node for node, _ in nodes_with_degree[: self.seed_size]]

        # Evaluate spread (if calculator available)
        # For now, we'll compute a simple approximation
        spread_value = sum(degree_centrality.get(node, 0.0) for node in selected) * len(selected)

        LOGGER.info("Degree Heuristic completed. Selected %d seeds", len(selected))

        return selected, spread_value


@dataclass
class BinaryPSO:
    """
    Binary Particle Swarm Optimization for influence maximization.

    Position: binary vector of seed sets (k ones)
    Velocity: probability of bit flip
    Update: pbest and gbest tracking
    """

    graph: PreprocessedGraph
    calculator: SSVCalculator
    seed_size: int
    population_size: int = 30
    max_iterations: int = 200
    w: float = 0.7  # Inertia weight
    c1: float = 1.5  # Cognitive coefficient
    c2: float = 1.5  # Social coefficient
    v_max: float = 6.0  # Maximum velocity
    random_seed: Optional[int] = None

    def __post_init__(self) -> None:
        """Initialize PSO optimizer."""
        self.rng = random.Random(self.random_seed)
        self.nodes = list(self.graph.graph.nodes())
        self.num_nodes = len(self.nodes)
        self.node_to_index = {node: i for i, node in enumerate(self.nodes)}
        self.index_to_node = {i: node for i, node in enumerate(self.nodes)}

    def _initialize_particle(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """Initialize a single particle with random position and velocity."""
        # Random position (binary vector with exactly k ones)
        position = np.zeros(self.num_nodes, dtype=int)
        selected_indices = self.rng.sample(range(self.num_nodes), self.seed_size)
        position[selected_indices] = 1

        # Random velocity
        velocity = np.array([self.rng.uniform(-self.v_max, self.v_max) for _ in range(self.num_nodes)])

        # Evaluate fitness
        seeds = {self.index_to_node[i] for i in range(self.num_nodes) if position[i] == 1}
        fitness = float(self.calculator.calculate_ssv(list(seeds), deterministic=False)[0])

        return position, velocity, fitness

    def _repair_position(self, position: np.ndarray) -> np.ndarray:
        """Repair position to ensure exactly k ones."""
        current_ones = int(np.sum(position))
        target_ones = self.seed_size

        if current_ones == target_ones:
            return position

        position = position.copy()

        if current_ones > target_ones:
            # Remove excess ones
            ones_indices = list(np.where(position == 1)[0])
            to_remove = self.rng.sample(ones_indices, current_ones - target_ones)
            position[to_remove] = 0
        else:
            # Add more ones
            zeros_indices = list(np.where(position == 0)[0])
            needed = target_ones - current_ones
            to_add = self.rng.sample(zeros_indices, min(needed, len(zeros_indices)))
            position[to_add] = 1

        return position

    def optimize(self) -> Tuple[List[int], float, List[float]]:
        """
        Run binary PSO optimization.

        Returns:
            Tuple of (best_seeds, best_fitness, fitness_history).
        """
        LOGGER.info(
            "Running Binary PSO (N=%d, T=%d, k=%d)",
            self.population_size,
            self.max_iterations,
            self.seed_size,
        )

        # Initialize population
        particles = []
        pbest_positions = []
        pbest_fitnesses = []

        for _ in range(self.population_size):
            pos, vel, fit = self._initialize_particle()
            particles.append((pos, vel))
            pbest_positions.append(pos.copy())
            pbest_fitnesses.append(fit)

        # Initialize gbest
        gbest_idx = np.argmax(pbest_fitnesses)
        gbest_position = pbest_positions[gbest_idx].copy()
        gbest_fitness = pbest_fitnesses[gbest_idx]

        fitness_history = [gbest_fitness]

        # Main PSO loop
        for iteration in range(self.max_iterations):
            for i in range(self.population_size):
                pos, vel = particles[i]

                # Update velocity
                r1 = np.array([self.rng.random() for _ in range(self.num_nodes)])
                r2 = np.array([self.rng.random() for _ in range(self.num_nodes)])

                vel = (
                    self.w * vel
                    + self.c1 * r1 * (pbest_positions[i] - pos)
                    + self.c2 * r2 * (gbest_position - pos)
                )

                # Clamp velocity
                vel = np.clip(vel, -self.v_max, self.v_max)

                # Update position using sigmoid transfer function
                sigmoid_vel = 1 / (1 + np.exp(-vel))
                rand_values = np.array([self.rng.random() for _ in range(self.num_nodes)])
                new_pos = (rand_values < sigmoid_vel).astype(int)

                # Repair position
                new_pos = self._repair_position(new_pos)

                # Evaluate fitness
                seeds = {self.index_to_node[j] for j in range(self.num_nodes) if new_pos[j] == 1}
                fitness = float(self.calculator.calculate_ssv(list(seeds), deterministic=False)[0])

                # Update pbest
                if fitness > pbest_fitnesses[i]:
                    pbest_positions[i] = new_pos.copy()
                    pbest_fitnesses[i] = fitness

                # Update gbest
                if fitness > gbest_fitness:
                    gbest_position = new_pos.copy()
                    gbest_fitness = fitness

                particles[i] = (new_pos, vel)

            fitness_history.append(gbest_fitness)

            if (iteration + 1) % 20 == 0 or iteration == 0:
                LOGGER.info(
                    "Iteration %d/%d: Best fitness = %.2f",
                    iteration + 1,
                    self.max_iterations,
                    gbest_fitness,
                )

        # Convert best position to seed list
        best_seeds = [self.index_to_node[i] for i in range(self.num_nodes) if gbest_position[i] == 1]

        LOGGER.info("Binary PSO completed. Final best fitness = %.2f", gbest_fitness)

        return best_seeds, float(gbest_fitness), fitness_history


@dataclass
class CuckooSearch:
    """
    Cuckoo Search Optimization for influence maximization.

    Uses Lévy flights for exploration and elitism for exploitation.
    """

    graph: PreprocessedGraph
    calculator: SSVCalculator
    seed_size: int
    population_size: int = 30
    max_iterations: int = 200
    pa: float = 0.25  # Discovery rate (probability of abandoning nest)
    levy_exponent: float = 1.5  # Beta parameter for Lévy flight
    random_seed: Optional[int] = None

    def __post_init__(self) -> None:
        """Initialize Cuckoo Search optimizer."""
        self.rng = random.Random(self.random_seed)
        self.nodes = list(self.graph.graph.nodes())
        self.num_nodes = len(self.nodes)
        self.node_to_index = {node: i for i, node in enumerate(self.nodes)}
        self.index_to_node = {i: node for i, node in enumerate(self.nodes)}

    def _initialize_nest(self) -> Tuple[np.ndarray, float]:
        """Initialize a single nest (solution)."""
        # Random binary vector with exactly k ones
        position = np.zeros(self.num_nodes, dtype=int)
        selected_indices = self.rng.sample(range(self.num_nodes), self.seed_size)
        position[selected_indices] = 1

        # Evaluate fitness
        seeds = {self.index_to_node[i] for i in range(self.num_nodes) if position[i] == 1}
        fitness = float(self.calculator.calculate_ssv(list(seeds), deterministic=False)[0])

        return position, fitness

    def _levy_flight(self, size: int) -> int:
        """Generate Lévy flight step size."""
        beta = self.levy_exponent
        u = self.rng.random()
        step = int(size * (u ** (-1.0 / beta)))
        return min(step, size % (self.num_nodes // 2) if self.num_nodes > 2 else step)

    def _repair_position(self, position: np.ndarray) -> np.ndarray:
        """Repair position to ensure exactly k ones."""
        current_ones = int(np.sum(position))
        target_ones = self.seed_size

        if current_ones == target_ones:
            return position

        position = position.copy()

        if current_ones > target_ones:
            ones_indices = np.where(position == 1)[0]
            to_remove = self.rng.choice(ones_indices, size=current_ones - target_ones, replace=False)
            position[to_remove] = 0
        else:
            zeros_indices = np.where(position == 0)[0]
            needed = target_ones - current_ones
            to_add = self.rng.choice(zeros_indices, size=min(needed, len(zeros_indices)), replace=False)
            position[to_add] = 1

        return position

    def optimize(self) -> Tuple[List[int], float, List[float]]:
        """
        Run Cuckoo Search optimization.

        Returns:
            Tuple of (best_seeds, best_fitness, fitness_history).
        """
        LOGGER.info(
            "Running Cuckoo Search (N=%d, T=%d, k=%d)",
            self.population_size,
            self.max_iterations,
            self.seed_size,
        )

        # Initialize population
        nests = []
        fitnesses = []

        for _ in range(self.population_size):
            pos, fit = self._initialize_nest()
            nests.append(pos)
            fitnesses.append(fit)

        # Track best solution
        best_idx = np.argmax(fitnesses)
        best_position = nests[best_idx].copy()
        best_fitness = fitnesses[best_idx]

        fitness_history = [best_fitness]

        # Main Cuckoo Search loop
        for iteration in range(self.max_iterations):
            # Generate new solutions using Lévy flights
            for i in range(self.population_size):
                # Lévy flight
                step_size = self._levy_flight(self.num_nodes)
                new_pos = nests[i].copy()

                # Randomly flip bits based on Lévy flight step
                if step_size > 0:
                    num_flips = min(step_size, self.seed_size)
                    ones_indices = np.where(new_pos == 1)[0]
                    zeros_indices = np.where(new_pos == 0)[0]

                    if len(ones_indices) > 0 and len(zeros_indices) > 0:
                        num_to_flip = min(num_flips, len(ones_indices), len(zeros_indices))
                        to_remove = self.rng.sample(list(ones_indices), num_to_flip)
                        to_add = self.rng.sample(list(zeros_indices), num_to_flip)
                        new_pos[to_remove] = 0
                        new_pos[to_add] = 1

                # Repair position
                new_pos = self._repair_position(new_pos)

                # Evaluate fitness
                seeds = {self.index_to_node[j] for j in range(self.num_nodes) if new_pos[j] == 1}
                new_fitness = float(self.calculator.calculate_ssv(list(seeds), deterministic=False)[0])

                # Replace if better
                if new_fitness > fitnesses[i]:
                    nests[i] = new_pos
                    fitnesses[i] = new_fitness

                    # Update best
                    if new_fitness > best_fitness:
                        best_position = new_pos.copy()
                        best_fitness = new_fitness

            # Abandon worst nests (discovery of alien eggs)
            num_abandon = int(self.pa * self.population_size)
            if num_abandon > 0:
                worst_indices = np.argsort(fitnesses)[:num_abandon]
                for idx in worst_indices:
                    pos, fit = self._initialize_nest()
                    nests[idx] = pos
                    fitnesses[idx] = fit

                    # Update best
                    if fit > best_fitness:
                        best_position = pos.copy()
                        best_fitness = fit

            fitness_history.append(best_fitness)

            if (iteration + 1) % 20 == 0 or iteration == 0:
                LOGGER.info(
                    "Iteration %d/%d: Best fitness = %.2f",
                    iteration + 1,
                    self.max_iterations,
                    best_fitness,
                )

        # Convert best position to seed list
        best_seeds = [self.index_to_node[i] for i in range(self.num_nodes) if best_position[i] == 1]

        LOGGER.info("Cuckoo Search completed. Final best fitness = %.2f", best_fitness)

        return best_seeds, float(best_fitness), fitness_history


__all__ = [
    "GreedyCELF",
    "DegreeHeuristic",
    "BinaryPSO",
    "CuckooSearch",
]

