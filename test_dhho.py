"""Test script to verify DHHO algorithm functionality."""

import logging
from pathlib import Path

from data_preprocessing import load_and_preprocess_graph
from dhho_algorithm import create_dhho_optimizer
from ssv_calculator import create_ssv_calculator

logging.basicConfig(level=logging.INFO)

def main():
    """Test DHHO optimizer with IC model."""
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
    
    # Create DHHO optimizer
    print("Creating DHHO optimizer...")
    optimizer = create_dhho_optimizer(
        preprocessed,
        calculator=calculator,
        population_size=10,  # Smaller for testing
        max_iterations=50,   # Fewer iterations for testing
        seed_size=10,
        random_seed=42
    )
    
    print("\n" + "="*60)
    print("Running DHHO Optimization")
    print("="*60 + "\n")
    
    # Run optimization (using random initialization as per base HHO paper)
    best_solution, fitness_history = optimizer.optimize(strategy="random")
    
    print("\n" + "="*60)
    print("Optimization Complete")
    print("="*60)
    print(f"\nBest solution fitness: {best_solution.fitness:.2f}")
    print(f"Best solution seeds ({len(best_solution.seeds)}): {sorted(list(best_solution.seeds))[:15]}...")
    
    print(f"\nFitness history (first 10 and last 10 iterations):")
    print(f"  First 10: {[f'{f:.2f}' for f in fitness_history[:10]]}")
    print(f"  Last 10:  {[f'{f:.2f}' for f in fitness_history[-10:]]}")
    
    print(f"\nInitial fitness: {fitness_history[0]:.2f}")
    print(f"Final fitness:   {fitness_history[-1]:.2f}")
    print(f"Improvement:     {fitness_history[-1] - fitness_history[0]:.2f} ({((fitness_history[-1] / fitness_history[0] - 1) * 100):.1f}%)")

if __name__ == "__main__":
    main()
