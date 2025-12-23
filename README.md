# DHHO Influence Maximization Project

Complete Discrete Harris Hawks Optimization (DHHO) framework for influence maximization in social networks.

## Project Overview

This project implements a comprehensive DHHO-based influence maximization system with:
- Data preprocessing for Twitter SNAP dataset
- Multiple initialization strategies
- Efficient Six-Degree Spread Value (SSV) calculator
- DHHO optimization algorithm
- Baseline algorithms for comparison (Greedy, Degree, PSO, Cuckoo Search)
- Experimental framework with statistical analysis
- Comprehensive visualization tools

## Installation

### Prerequisites

```bash
pip install networkx pandas matplotlib seaborn numpy
```

### Required Python Version

Python 3.8 or higher

## Project Structure

```
mtp_project/
├── data_preprocessing.py      # Phase 1: Data loading and preprocessing
├── population_initialization.py # Phase 2: Initialization strategies
├── ssv_calculator.py          # Phase 3: SSV calculator
├── dhho_algorithm.py          # Phase 4: DHHO algorithm core
├── baselines.py               # Phase 5: Baseline algorithms
├── experiments.py             # Phase 6: Experimental framework
├── visualization.py           # Phase 7: Visualization utilities
├── main.py                    # Phase 8: Main integration script
├── twitter_combined.txt       # Twitter SNAP dataset
├── cache/                     # Cached preprocessed data
├── results/                   # Experimental results (CSV)
└── plots/                     # Generated plots (PNG)
```

## Quick Start

### 1. Prepare Dataset

Download the Twitter SNAP dataset (`twitter_combined.txt`) and place it in the project directory.

### 2. Run Complete Pipeline

```bash
python main.py
```

### 3. Custom Configuration

```bash
python main.py \
    --seed-sizes 10,20,30,50,70,100 \
    --num-runs 3 \
    --population-size 30 \
    --max-iterations 200 \
    --model IC \
    --max-edges 10000 \
    --output-dir ./results \
    --plots-dir ./plots
```

## Usage Examples

### Run Individual Modules

#### Preprocess Data Only

```python
from data_preprocessing import load_and_preprocess_graph
from pathlib import Path

preprocessed = load_and_preprocess_graph(
    Path("twitter_combined.txt"),
    max_edges=10000
)
```

#### Run DHHO Only

```python
from dhho_algorithm import create_dhho_optimizer
from ssv_calculator import create_ssv_calculator

# Create calculator
calculator = create_ssv_calculator(
    preprocessed,
    model="IC",
    max_depth=6
)

# Create optimizer
optimizer = create_dhho_optimizer(
    preprocessed,
    calculator,
    population_size=30,
    max_iterations=200,
    seed_size=50
)

# Run optimization
best_solution, fitness_history = optimizer.optimize(strategy="hybrid")
```

#### Run Experiments

```python
from experiments import ExperimentConfig, ExperimentRunner

config = ExperimentConfig(
    seed_sizes=[10, 20, 30, 50],
    num_runs=3,
    population_size=30,
    max_iterations=200
)

runner = ExperimentRunner(preprocessed, config)
results = runner.run_all_experiments()
runner.save_results_csv("results.csv")
```

#### Generate Plots

```python
from visualization import VisualizationGenerator

visualizer = VisualizationGenerator(results, output_dir="./plots")
plots = visualizer.generate_all_plots()
```

## Command-Line Options

```
--seed-sizes           Comma-separated list of seed sizes (default: 10,20,30,50)
--num-runs             Number of independent runs (default: 3)
--population-size      Population size N (default: 30)
--max-iterations       Maximum iterations T (default: 200)
--model                Diffusion model IC or LT (default: IC)
--max-edges            Maximum number of edges to load (default: 10000)
--ssv-max-depth        Maximum depth for SSV (default: 6)
--ssv-propagation-prob Propagation probability for IC (default: 0.01)
--output-dir           Output directory for results (default: ./results)
--plots-dir            Output directory for plots (default: ./plots)
--skip-preprocessing   Skip preprocessing if cached
--skip-experiments     Skip experiments and only generate plots
--skip-plots           Skip plot generation
--random-seed          Random seed for reproducibility
--verbose              Enable verbose logging
```

## Algorithm Details

### DHHO (Discrete Harris Hawks Optimization)

- **Encoding**: Binary vector with exactly k ones (seed nodes)
- **Exploration**: Lévy flight-inspired bit flips
- **Exploitation**: Soft siege and hard siege strategies
- **Fitness**: SSV (Six-Degree Spread Value) for fast evaluation
- **Elitism**: Preserves best solution across iterations

### Baseline Algorithms

1. **Greedy CELF**: Cost-Effective Lazy Forward selection
2. **Degree Heuristic**: Select top-k nodes by degree centrality
3. **Binary PSO**: Binary Particle Swarm Optimization
4. **Cuckoo Search**: Lévy flight-based optimization

### SSV Calculator

- Depth-limited BFS (default: 6 hops)
- Supports IC and LT diffusion models
- Fast approximation for fitness evaluation
- Periodic Monte Carlo validation 

## Output Files

### Results (CSV)  

- `results/experiment_results.csv`: Complete experimental results

### Plots (PNG)

- `plots/convergence_comparison.png`: Convergence comparison across algorithms
- `plots/seed_size_analysis.png`: DHHO performance across seed sizes
- `plots/spread_boxplot.png`: Spread distribution across runs
- `plots/runtime_comparison.png`: Runtime comparison (log scale)
- `plots/spread_vs_seed_size.png`: Spread vs seed size trade-off
- `plots/speedup_factors.png`: Speedup factors (DHHO vs baselines)

## Performance Expectations

For Twitter dataset with 10,000 edges (281 nodes):
- DHHO-SSV spread for k=50: ~115-126 nodes
- Runtime for DHHO: ~60-120 seconds (varies with iterations)
- Speedup over Greedy: ~2-5x (estimated)
- SSV accuracy: >95% (compared to Monte Carlo)

## Troubleshooting

### Out of Memory

- Reduce `--max-edges` (e.g., `--max-edges 5000`)
- Reduce `--population-size` (e.g., `--population-size 20`)
- Reduce `--num-runs` for testing

### Slow Execution

- Reduce `--max-iterations` for testing (e.g., `--max-iterations 50`)
- Reduce `--seed-sizes` to fewer values
- Use smaller dataset (`--max-edges 5000`)

### Missing Dependencies

```bash
pip install --upgrade networkx pandas matplotlib seaborn numpy
```

## Citation

If you use this code, please cite:

```
Kempe, D., Kleinberg, J., & Tardos, É. (2003).
Maximizing the spread of influence through a social network.
Proceedings of the ninth ACM SIGKDD international conference 
on Knowledge discovery and data mining, 137-146.
```

## License

This project is provided for educational and research purposes.

## Contact

For questions or issues, please refer to the project documentation.





