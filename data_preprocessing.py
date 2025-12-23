"""
Phase 1: Data preprocessing and network analysis for DHHO Influence Maximization.

This module loads the Twitter SNAP dataset, extracts the largest strongly connected
component, computes descriptive statistics, normalizes edge weights for the Linear
Threshold (LT) diffusion model, precomputes neighborhood structures, and caches
centrality scores.

The resulting preprocessed graph object encapsulates all metadata required by the
subsequent phases of the project.
"""

from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import networkx as nx


LOGGER = logging.getLogger(__name__)


DEFAULT_CACHE_DIR = Path("./cache")
DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class PreprocessedGraph:
    """Container for the processed network and associated metadata."""

    graph: nx.DiGraph
    stats: Dict[str, float]
    centrality: Dict[str, Dict[int, float]] = field(default_factory=dict)

    def to_json_metadata(self) -> str:
        """Serialize high-level statistics and metadata to JSON."""
        payload = {
            "stats": self.stats,
            "centrality_keys": list(self.centrality.keys()),
        }
        return json.dumps(payload, indent=2)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logger once for the project."""
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=level,
            format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        )


def load_and_preprocess_graph(
    filepath: Path,
    cache_dir: Optional[Path] = DEFAULT_CACHE_DIR,
    betweenness_sample_size: int = 500,
    max_edges: Optional[int] = None,
) -> PreprocessedGraph:
    """
    Load the Twitter graph, extract the LCC, normalize LT weights, and compute metadata.

    Args:
        filepath: Path to the `twitter_combined.txt` edge-list file.
        cache_dir: Directory to store intermediate artifacts (centrality, stats).
        betweenness_sample_size: Sample size for approximating betweenness centrality
            to keep computation tractable on large graphs (k parameter in NetworkX).
        max_edges: Maximum number of edges to read from the file (None = no limit, default: None).

    Returns:
        PreprocessedGraph with NetworkX DiGraph and computed metadata.
    """
    configure_logging()
    if max_edges is not None:
        LOGGER.info("Loading Twitter SNAP graph from %s (limiting to first %d edges)", filepath, max_edges)
    else:
        LOGGER.info("Loading Twitter SNAP graph from %s (full dataset)", filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"Edge list file not found: {filepath}")

    # Read edges from file (with optional limit)
    graph = nx.DiGraph()
    edge_count = 0
    
    with filepath.open("r", encoding="utf-8") as fin:
        for line in fin:
            if max_edges is not None and edge_count >= max_edges:
                break
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    u, v = int(parts[0]), int(parts[1])
                    # Assign default weight (0.01 for IC model propagation probability)
                    # These will be normalized later for LT model
                    graph.add_edge(u, v, weight=0.01)
                    edge_count += 1
                    if edge_count % 100000 == 0:
                        LOGGER.info("Loaded %d edges so far...", edge_count)
                except ValueError:
                    continue
    
    LOGGER.info("Loaded raw graph with %d nodes and %d edges", graph.number_of_nodes(), graph.number_of_edges())

    graph = extract_lcc(graph)
    LOGGER.info("Largest strongly connected component size: %d nodes, %d edges", graph.number_of_nodes(), graph.number_of_edges())

    normalize_lt_weights(graph)
    precompute_neighborhoods(graph)

    stats = compute_graph_statistics(graph)
    LOGGER.info("Graph statistics: %s", stats)

    centrality = compute_centrality(
        graph,
        cache_dir=cache_dir,
        betweenness_sample_size=betweenness_sample_size,
    )

    return PreprocessedGraph(graph=graph, stats=stats, centrality=centrality)


def extract_lcc(graph: nx.DiGraph) -> nx.DiGraph:
    """
    Extract the largest strongly connected component from the graph.

    Returns:
        Subgraph induced by the largest SCC, as a new directed graph.
    """
    if graph.number_of_nodes() == 0:
        raise ValueError("Input graph is empty; cannot extract LCC.")

    components = list(nx.strongly_connected_components(graph))
    largest_component = max(components, key=len)
    lcc = graph.subgraph(largest_component).copy()
    LOGGER.debug(
        "Extracted LCC with %d nodes (%.2f%% of original).",
        lcc.number_of_nodes(),
        100.0 * lcc.number_of_nodes() / graph.number_of_nodes(),
    )
    return lcc


def normalize_lt_weights(graph: nx.DiGraph) -> None:
    """
    Normalize incoming edge weights to satisfy LT model constraint (sum to 1).

    The function updates the 'weight' attribute of each edge in-place. If a node
    has zero incoming weight sum, its edges retain their original weights.
    """
    for node in graph.nodes:
        in_edges = graph.in_edges(node, data=True)
        total_weight = sum(attr.get("weight", 1.0) for _, _, attr in in_edges)
        if total_weight == 0.0:
            continue
        for u, v, attr in graph.in_edges(node, data=True):
            attr["weight"] = attr.get("weight", 1.0) / total_weight


def precompute_neighborhoods(graph: nx.DiGraph) -> None:
    """
    Store adjacency structures for efficient lookup in later phases.

    Adds the following entries to graph.graph metadata:
        - 'out_neighbors': Dict[node, List[int]]
        - 'in_neighbors': Dict[node, List[int]]
    """
    graph.graph["out_neighbors"] = {node: list(graph.successors(node)) for node in graph.nodes}
    graph.graph["in_neighbors"] = {node: list(graph.predecessors(node)) for node in graph.nodes}


def compute_graph_statistics(graph: nx.DiGraph) -> Dict[str, float]:
    """Compute basic structural statistics for reporting."""
    nodes = graph.number_of_nodes()
    edges = graph.number_of_edges()
    density = nx.density(graph)
    avg_degree = sum(dict(graph.degree()).values()) / nodes if nodes > 0 else 0.0
    strongly_connected = nx.is_strongly_connected(graph)

    stats = {
        "nodes": nodes,
        "edges": edges,
        "density": density,
        "average_degree": avg_degree,
        "strongly_connected": strongly_connected,
    }
    return stats


def compute_centrality(
    graph: nx.DiGraph,
    cache_dir: Optional[Path] = None,
    betweenness_sample_size: int = 500,
) -> Dict[str, Dict[int, float]]:
    """
    Compute (and cache) degree, betweenness, and closeness centrality scores.

    Betweenness is approximated using the `k`-node sampling approach to improve
    scalability on large graphs. Results are cached as pickle files when a cache
    directory is provided.
    """
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)

    def load_cache(name: str) -> Optional[Dict[int, float]]:
        if not cache_dir:
            return None
        cache_path = cache_dir / f"{name}.pkl"
        if cache_path.exists():
            LOGGER.info("Loading cached %s centrality from %s", name, cache_path)
            with cache_path.open("rb") as fin:
                return pickle.load(fin)
        return None

    def save_cache(name: str, data: Dict[int, float]) -> None:
        if not cache_dir:
            return
        cache_path = cache_dir / f"{name}.pkl"
        with cache_path.open("wb") as fout:
            pickle.dump(data, fout)
        LOGGER.info("Saved %s centrality cache to %s", name, cache_path)

    centrality: Dict[str, Dict[int, float]] = {}

    degree = load_cache("degree_centrality")
    if degree is None:
        LOGGER.info("Computing degree centrality...")
        degree = nx.degree_centrality(graph)
        save_cache("degree_centrality", degree)
    centrality["degree"] = degree

    closeness = load_cache("closeness_centrality")
    if closeness is None:
        LOGGER.info("Computing closeness centrality...")
        closeness = nx.closeness_centrality(graph)
        save_cache("closeness_centrality", closeness)
    centrality["closeness"] = closeness

    betweenness = load_cache("betweenness_centrality")
    if betweenness is None:
        # Adjust sample size if it's larger than the number of nodes
        num_nodes = graph.number_of_nodes()
        actual_sample_size = min(betweenness_sample_size, num_nodes)
        if actual_sample_size < betweenness_sample_size:
            LOGGER.info(
                "Adjusting betweenness sample size from %d to %d (graph has only %d nodes)",
                betweenness_sample_size,
                actual_sample_size,
                num_nodes,
            )
        LOGGER.info("Computing betweenness centrality with sample size k=%d...", actual_sample_size)
        betweenness = nx.betweenness_centrality(graph, k=actual_sample_size, normalized=True, seed=42)
        save_cache("betweenness_centrality", betweenness)
    centrality["betweenness"] = betweenness

    return centrality


__all__ = [
    "PreprocessedGraph",
    "load_and_preprocess_graph",
    "extract_lcc",
    "normalize_lt_weights",
    "precompute_neighborhoods",
    "compute_graph_statistics",
    "compute_centrality",
]

