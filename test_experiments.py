"""Test script to verify experimental framework functionality."""

import logging
from pathlib import Path

from data_preprocessing import load_and_preprocess_graph
from experiments import ExperimentConfig, ExperimentRunner

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

def main():
    """Test experimental framework with a small-scale run."""
    filepath = Path("twitter_combined.txt")
    
    print("Loading preprocessed graph...")
    preprocessed = load_and_preprocess_graph(filepath, max_edges=10000)
    
    print(f"\nGraph loaded: {preprocessed.graph.number_of_nodes()} nodes, "
          f"{preprocessed.graph.number_of_edges()} edges\n")
    
    # Create experiment configuration (smaller scale for testing)
    config = ExperimentConfig(
        seed_sizes=[10, 20],  # Smaller for testing
        num_runs=2,  # Fewer runs for testing
        population_size=10,  # Smaller population
        max_iterations=30,  # Fewer iterations for testing
        diffusion_model="IC",
        ssv_max_depth=6,
        ssv_propagation_prob=0.01,
        random_seed=42,
        output_dir=Path("./results"),
        run_baselines=True,
        run_dhho=True,
    )
    
    print("="*60)
    print("Experimental Configuration")
    print("="*60)
    print(f"Seed sizes: {config.seed_sizes}")
    print(f"Number of runs: {config.num_runs}")
    print(f"Population size: {config.population_size}")
    print(f"Max iterations: {config.max_iterations}")
    print(f"Diffusion model: {config.diffusion_model}")
    print(f"Output directory: {config.output_dir}\n")
    
    # Create experiment runner
    runner = ExperimentRunner(preprocessed, config)
    
    # Run experiments
    print("="*60)
    print("Running Experiments")
    print("="*60 + "\n")
    
    results = runner.run_all_experiments()
    
    # Generate summary statistics
    print("\n" + "="*60)
    print("Summary Statistics")
    print("="*60)
    summary = runner.generate_summary_statistics()
    if summary is not None:
        print(summary)
    
    # Compare algorithms
    print("\n" + "="*60)
    print("Algorithm Comparison")
    print("="*60)
    comparison = runner.compare_algorithms()
    if comparison is not None:
        print(comparison.to_string())
    
    # Save results
    print("\n" + "="*60)
    print("Saving Results")
    print("="*60)
    csv_path = runner.save_results_csv("test_results.csv")
    if csv_path:
        print(f"Results saved to: {csv_path}")
    
    print("\n" + "="*60)
    print("Experiment Test Complete")
    print("="*60)
    print(f"Total results collected: {len(results)}")

if __name__ == "__main__":
    main()





