# Influence Maximization Solver (Python)
# Based on "Maximizing the Spread of Influence through a Social Network" (Kempe et al., 2003)
#
# Implements the greedy hill-climbing algorithm with Monte Carlo influence estimation
# for the Independent Cascade (IC) and Linear Threshold (LT) models.

from __future__ import annotations

import argparse
import math
import random
from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple


@dataclass
class Edge:
    to: int
    weight: float


@dataclass
class Graph:
    n: int
    out: List[List[Edge]]
    in_: List[List[Edge]]

    @classmethod
    def from_file(cls, path: Path) -> "Graph":
        with path.open("r", encoding="utf-8") as fin:
            header = fin.readline()
            if not header:
                raise ValueError("Graph file is empty.")
            parts = header.split()
            if len(parts) != 2:
                raise ValueError("Malformed header. Expected: 'n m'")
            n, m = map(int, parts)
            out: List[List[Edge]] = [[] for _ in range(n)]
            in_: List[List[Edge]] = [[] for _ in range(n)]

            for i in range(m):
                line = fin.readline()
                if not line:
                    raise ValueError(f"Expected {m} edges, file ended early at edge {i}.")
                edge_parts = line.split()
                if len(edge_parts) != 3:
                    raise ValueError(f"Malformed edge on line {i + 2}. Expected 'u v weight'.")
                u, v = map(int, edge_parts[:2])
                weight = float(edge_parts[2])
                if not (0 <= u < n) or not (0 <= v < n):
                    raise ValueError(f"Edge endpoints out of range on line {i + 2}: ({u}, {v}).")
                out[u].append(Edge(v, weight))
                in_[v].append(Edge(u, weight))

        return cls(n=n, out=out, in_=in_)


class DiffusionModel(Enum):
    INDEPENDENT_CASCADE = "IC"
    LINEAR_THRESHOLD = "LT"

    @classmethod
    def parse(cls, value: str) -> "DiffusionModel":
        normalized = value.strip().upper()
        try:
            return DiffusionModel(normalized)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"Unknown diffusion model '{value}'. Valid options: IC, LT."
            ) from exc


def simulate_independent_cascade(
    graph: Graph,
    seeds: Sequence[int],
    simulations: int,
    rng: random.Random,
) -> float:
    if simulations <= 0:
        raise ValueError("Number of simulations must be positive.")

    total = 0
    active = [False] * graph.n

    for _ in range(simulations):
        for node in range(graph.n):
            active[node] = False

        queue: deque[int] = deque()
        for s in seeds:
            if not active[s]:
                active[s] = True
                queue.append(s)

        activated = len(queue)

        while queue:
            u = queue.popleft()
            for edge in graph.out[u]:
                if active[edge.to]:
                    continue
                if rng.random() <= edge.weight:
                    active[edge.to] = True
                    queue.append(edge.to)
                    activated += 1

        total += activated

    return total / simulations


def simulate_linear_threshold(
    graph: Graph,
    seeds: Sequence[int],
    simulations: int,
    rng: random.Random,
) -> float:
    if simulations <= 0:
        raise ValueError("Number of simulations must be positive.")

    total = 0
    active = [False] * graph.n
    thresholds = [0.0] * graph.n

    for _ in range(simulations):
        for node in range(graph.n):
            active[node] = False
            thresholds[node] = rng.random()

        queue: deque[int] = deque()
        for s in seeds:
            if not active[s]:
                active[s] = True
                queue.append(s)

        while queue:
            u = queue.popleft()
            for edge in graph.out[u]:
                if active[edge.to]:
                    continue
                influence = sum(
                    in_edge.weight for in_edge in graph.in_[edge.to] if active[in_edge.to]
                )
                if influence >= thresholds[edge.to]:
                    active[edge.to] = True
                    queue.append(edge.to)

        total += sum(active)

    return total / simulations


def estimate_spread(
    graph: Graph,
    seeds: Sequence[int],
    simulations: int,
    model: DiffusionModel,
    rng: random.Random,
) -> float:
    if not seeds:
        return 0.0
    if model == DiffusionModel.INDEPENDENT_CASCADE:
        return simulate_independent_cascade(graph, seeds, simulations, rng)
    if model == DiffusionModel.LINEAR_THRESHOLD:
        return simulate_linear_threshold(graph, seeds, simulations, rng)
    raise ValueError(f"Unsupported diffusion model: {model}")


def greedy_influence_maximization(
    graph: Graph,
    k: int,
    simulations: int,
    model: DiffusionModel,
    base_seed: int | None = None,
) -> Tuple[List[int], float]:
    if k <= 0:
        raise ValueError("Seed set size k must be positive.")
    if simulations <= 0:
        raise ValueError("Number of simulations must be positive.")
    if k > graph.n:
        raise ValueError("Seed set size k cannot exceed number of nodes.")

    seeds: List[int] = []
    selected = [False] * graph.n

    if base_seed is None:
        base_seed = random.SystemRandom().randint(0, 2**63 - 1)

    print(
        f"Running greedy influence maximization ({model.value})\n"
        f"Nodes: {graph.n}, k = {k}, simulations per evaluation = {simulations}"
    )

    best_spread = 0.0

    for i in range(k):
        candidate_best_node = -1
        candidate_best_spread = -math.inf

        for v in range(graph.n):
            if selected[v]:
                continue
            candidate = seeds + [v]
            rng = random.Random(base_seed + i * graph.n + v)
            spread = estimate_spread(graph, candidate, simulations, model, rng)
            if spread > candidate_best_spread:
                candidate_best_spread = spread
                candidate_best_node = v

        if candidate_best_node == -1:
            break

        seeds.append(candidate_best_node)
        selected[candidate_best_node] = True
        best_spread = candidate_best_spread
        print(
            f"Step {i + 1}: selected node {candidate_best_node}, "
            f"estimated spread = {candidate_best_spread:.4f}"
        )

    final_rng = random.Random(base_seed ^ 0x9E3779B97F4A7C15)
    final_spread = estimate_spread(graph, seeds, simulations * 5, model, final_rng)

    return seeds, final_spread


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Greedy influence maximization solver (IC/LT models).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("k", type=int, help="Number of seed nodes to select.")
    parser.add_argument(
        "simulations", type=int, help="Monte Carlo simulations per marginal gain evaluation."
    )
    parser.add_argument("graph_file", type=Path, help="Path to graph description file.")
    parser.add_argument(
        "model", type=DiffusionModel.parse, help="Diffusion model: IC or LT."
    )
    parser.add_argument(
        "--report-simulations",
        type=int,
        default=5,
        help="Multiplier for simulations when reporting the final spread estimate.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Base PRNG seed (defaults to system randomness).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    graph = Graph.from_file(args.graph_file)
    seeds, final_spread = greedy_influence_maximization(
        graph=graph,
        k=args.k,
        simulations=args.simulations,
        model=args.model,
        base_seed=args.seed,
    )

    if args.report_simulations != 5:
        final_rng = random.Random((args.seed or 0) ^ 0xDEADBEEF)
        final_spread = estimate_spread(
            graph,
            seeds,
            args.simulations * args.report_simulations,
            args.model,
            final_rng,
        )

    print("\nSelected seed set:", " ".join(map(str, seeds)))
    print(f"Estimated influence spread: {final_spread:.4f}")


if __name__ == "__main__":
    main()






