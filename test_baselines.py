"""Test script to verify baseline algorithms functionality."""

import logging
from pathlib import Path

from baselines import BinaryPSO, CuckooSearch, DegreeHeuristic, GreedyCELF
from data_preprocessing import load_and_preprocess_graph
from ssv_calculator import create_ssv_calculator

logging.basicConfig(level=logging.INFO)

def main():
    """Test all baseline algorithms."""
    filepath = Path("twitter_combined.txt")
    
    print("Loading preprocessed graph...")
    preprocessed = load_and_preprocess_graph(filepath, max_edges=10000)
    
    print(f"\nGraph loaded: {preprocessed.graph.number_of_nodes()} nodes, "
          f"{preprocessed.graph.number_of_edges()} edges\n")
    
    # Create SSV calculator for IC model
    print("Creating SSV calculator...")
    calculator = create_ssv_calculator(
        preprocessed,
        model="IC",
        max_depth=6,
        propagation_prob=0.01,
        random_seed=42
    )
    
    seed_size = 10  # Smaller for testing
    
    # Test Degree Heuristic (fastest)
    print("\n" + "="*60)
    print("Testing Degree Heuristic")
    print("="*60)
    degree_heuristic = DegreeHeuristic(preprocessed, seed_size=seed_size)
    degree_seeds, degree_spread = degree_heuristic.select_seeds()
    print(f"Selected {len(degree_seeds)} seeds")
    print(f"Estimated spread: {degree_spread:.2f}")
    print(f"Seeds: {sorted(degree_seeds)[:10]}...")
    
    # Test Greedy CELF
    print("\n" + "="*60)
    print("Testing Greedy CELF")
    print("="*60)
    greedy = GreedyCELF(
        preprocessed,
        calculator=calculator,
        seed_size=seed_size,
        random_seed=42
    )
    greedy_seeds, greedy_spread = greedy.select_seeds()
    print(f"Selected {len(greedy_seeds)} seeds")
    print(f"Final spread: {greedy_spread:.2f}")
    print(f"Seeds: {sorted(greedy_seeds)[:10]}...")
    
    # Test Binary PSO (fewer iterations for testing)
    print("\n" + "="*60)
    print("Testing Binary PSO")
    print("="*60)
    pso = BinaryPSO(
        preprocessed,
        calculator=calculator,
        seed_size=seed_size,
        population_size=10,
        max_iterations=30,
        random_seed=42
    )
    pso_seeds, pso_spread, pso_history = pso.optimize()
    print(f"Selected {len(pso_seeds)} seeds")
    print(f"Final spread: {pso_spread:.2f}")
    print(f"Initial fitness: {pso_history[0]:.2f}")
    print(f"Final fitness: {pso_history[-1]:.2f}")
    print(f"Improvement: {pso_history[-1] - pso_history[0]:.2f}")
    print(f"Seeds: {sorted(pso_seeds)[:10]}...")
    
    # Test Cuckoo Search (fewer iterations for testing)
    print("\n" + "="*60)
    print("Testing Cuckoo Search")
    print("="*60)
    cuckoo = CuckooSearch(
        preprocessed,
        calculator=calculator,
        seed_size=seed_size,
        population_size=10,
        max_iterations=30,
        random_seed=42
    )
    cuckoo_seeds, cuckoo_spread, cuckoo_history = cuckoo.optimize()
    print(f"Selected {len(cuckoo_seeds)} seeds")
    print(f"Final spread: {cuckoo_spread:.2f}")
    print(f"Initial fitness: {cuckoo_history[0]:.2f}")
    print(f"Final fitness: {cuckoo_history[-1]:.2f}")
    print(f"Improvement: {cuckoo_history[-1] - cuckoo_history[0]:.2f}")
    print(f"Seeds: {sorted(cuckoo_seeds)[:10]}...")
    
    # Summary comparison
    print("\n" + "="*60)
    print("Summary Comparison")
    print("="*60)
    print(f"Degree Heuristic:  {degree_spread:.2f}")
    print(f"Greedy CELF:       {greedy_spread:.2f}")
    print(f"Binary PSO:        {pso_spread:.2f}")
    print(f"Cuckoo Search:     {cuckoo_spread:.2f}")

if __name__ == "__main__":
    main()





