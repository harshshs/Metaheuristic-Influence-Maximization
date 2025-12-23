"""Test script to verify SSV calculator functionality."""

import logging
from pathlib import Path

from data_preprocessing import load_and_preprocess_graph
from population_initialization import create_initial_population
from ssv_calculator import create_ssv_calculator

logging.basicConfig(level=logging.INFO)

def main():
    """Test SSV calculator with different models and seed sets."""
    filepath = Path("twitter_combined.txt")
    
    print("Loading preprocessed graph...")
    preprocessed = load_and_preprocess_graph(filepath, max_edges=10000)
    
    print(f"\nGraph loaded: {preprocessed.graph.number_of_nodes()} nodes, "
          f"{preprocessed.graph.number_of_edges()} edges\n")
    
    # Test both IC and LT models
    models = ["IC", "LT"]
    
    # Create a small test population
    test_population = create_initial_population(
        preprocessed,
        population_size=5,
        seed_size=10,
        strategy="random",
        random_seed=42
    )
    
    for model_name in models:
        print(f"\n{'='*60}")
        print(f"Testing {model_name} Model SSV Calculator")
        print('='*60)
        
        calculator = create_ssv_calculator(
            preprocessed,
            model=model_name,
            max_depth=6,
            propagation_prob=0.01,
            random_seed=42
        )
        
        # Test single seed set
        test_seeds = test_population[0]
        print(f"\nTesting with seed set: {sorted(test_seeds)[:10]}...")
        
        ssv_value, activated = calculator.calculate_ssv(test_seeds, deterministic=False)
        print(f"  SSV value: {ssv_value}")
        print(f"  Activated nodes: {len(activated)}")
        
        # Test deterministic calculation
        ssv_det, _ = calculator.calculate_ssv(test_seeds, deterministic=True)
        print(f"  SSV (deterministic): {ssv_det}")
        
        # Test batch calculation
        batch_results = calculator.batch_calculate(test_population, deterministic=False)
        print(f"\n  Batch calculation results for {len(test_population)} seed sets:")
        for i, result in enumerate(batch_results):
            print(f"    Seed set {i+1}: SSV = {result}")
        
        # Test validation against Monte Carlo (with fewer simulations for speed)
        print(f"\n  Validating against Monte Carlo (50 simulations)...")
        ssv_val, mc_avg, rel_error = calculator.calculate_with_validation(
            test_seeds,
            mc_simulations=50,
            deterministic_ssv=False
        )
        print(f"    SSV: {ssv_val}")
        print(f"    MC Average: {mc_avg:.2f}")
        print(f"    Relative Error: {rel_error*100:.2f}%")
        
        # Test with different depths
        print(f"\n  Testing different max depths:")
        for depth in [3, 4, 5, 6]:
            temp_calc = create_ssv_calculator(
                preprocessed,
                model=model_name,
                max_depth=depth,
                random_seed=42
            )
            ssv_depth, _ = temp_calc.calculate_ssv(test_seeds, deterministic=True)
            print(f"    Depth {depth}: SSV = {ssv_depth}")

if __name__ == "__main__":
    main()





