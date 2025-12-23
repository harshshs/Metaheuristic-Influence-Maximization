"""Test script to verify population initialization strategies."""

import logging
from pathlib import Path

from data_preprocessing import load_and_preprocess_graph
from population_initialization import create_initial_population

logging.basicConfig(level=logging.INFO)

def main():
    """Test population initialization with different strategies."""
    filepath = Path("twitter_combined.txt")
    
    print("Loading preprocessed graph...")
    preprocessed = load_and_preprocess_graph(filepath, max_edges=10000)
    
    print(f"\nGraph loaded: {preprocessed.graph.number_of_nodes()} nodes, "
          f"{preprocessed.graph.number_of_edges()} edges\n")
    
    population_size = 10  # Smaller for testing
    seed_size = 20
    
    strategies = ["random", "degree", "hybrid"]
    
    for strategy in strategies:
        print(f"\n{'='*60}")
        print(f"Testing {strategy.upper()} initialization")
        print('='*60)
        
        population = create_initial_population(
            preprocessed,
            population_size=population_size,
            seed_size=seed_size,
            strategy=strategy,
            random_seed=42
        )
        
        print(f"Generated {len(population)} individuals")
        print(f"Each individual has {len(population[0])} seeds")
        
        # Validate population
        all_valid = True
        all_seeds = set()
        for i, individual in enumerate(population):
            if len(individual) != seed_size:
                print(f"  ERROR: Individual {i} has {len(individual)} seeds (expected {seed_size})")
                all_valid = False
            if len(set(individual)) != len(individual):
                print(f"  ERROR: Individual {i} has duplicate seeds")
                all_valid = False
            all_seeds.update(individual)
        
        if all_valid:
            print(f"  OK: All individuals are valid")
        print(f"  Total unique seeds used: {len(all_seeds)}")
        print(f"  Sample individual: {sorted(population[0])[:10]}...")

if __name__ == "__main__":
    main()

