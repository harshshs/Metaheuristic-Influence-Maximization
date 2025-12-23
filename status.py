"""Quick status check for DHHO experiments."""
from pathlib import Path
from datetime import datetime
import os

results_file = Path("./results/experiment_results.csv")
expected_runs = 5 * 2 * 5  # 5 seed sizes * 2 runs * 5 algorithms = 50

print("=" * 60)
print("DHHO Experiment Status")
print("=" * 60)

if results_file.exists():
    with open(results_file, 'r') as f:
        lines = f.readlines()
    completed = len(lines) - 1  # Exclude header
    print(f"\nCompleted runs: {completed} / {expected_runs}")
    print(f"Progress: {(completed/expected_runs)*100:.1f}%")
    
    if completed >= expected_runs:
        print("\n✅ ALL EXPERIMENTS COMPLETE!")
    else:
        print(f"\n⏳ Still running... ({expected_runs - completed} runs remaining)")
    
    mtime = os.path.getmtime(results_file)
    last_update = datetime.fromtimestamp(mtime)
    print(f"\nLast update: {last_update.strftime('%Y-%m-%d %H:%M:%S')}")
else:
    print("\n⏳ No results file yet - process may be starting...")

print("\n" + "=" * 60)

