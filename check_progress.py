"""
Script to check the progress of the DHHO Influence Maximization pipeline.

This script checks:
1. If the main process is still running
2. Current status of results files
3. Progress based on completed experiments
4. Latest log entries if available
"""

import os
import sys
from pathlib import Path
from datetime import datetime
import subprocess
import platform

def check_python_processes():
    """Check if Python processes are running."""
    try:
        if platform.system() == "Windows":
            result = subprocess.run(
                ["tasklist", "/FI", "IMAGENAME eq python.exe", "/FO", "CSV"],
                capture_output=True,
                text=True,
                timeout=5
            )
            lines = result.stdout.strip().split('\n')
            # Filter out header and count actual python processes
            python_processes = [line for line in lines if 'python.exe' in line.lower() and 'python.exe' not in line.lower().split(',')[0]]
            return len(python_processes)
        else:
            result = subprocess.run(
                ["pgrep", "-f", "main.py"],
                capture_output=True,
                text=True,
                timeout=5
            )
            return len(result.stdout.strip().split('\n')) if result.stdout.strip() else 0
    except Exception as e:
        return None

def check_results_file():
    """Check the status of results file."""
    results_file = Path("./results/experiment_results.csv")
    if not results_file.exists():
        return None, None
    
    try:
        with open(results_file, 'r') as f:
            lines = f.readlines()
        
        if len(lines) <= 1:  # Only header
            return 0, None
        
        # Count completed runs
        completed_runs = len(lines) - 1  # Subtract header
        
        # Get last modification time
        mtime = os.path.getmtime(results_file)
        last_modified = datetime.fromtimestamp(mtime)
        
        return completed_runs, last_modified
    except Exception as e:
        return None, None

def check_expected_runs(seed_sizes=[10, 20, 25, 30, 50], num_runs=2, algorithms=5):
    """Calculate expected number of runs."""
    # Algorithms: DHHO, Binary_PSO, Cuckoo_Search, Greedy_CELF, Degree_Heuristic
    return len(seed_sizes) * num_runs * algorithms

def check_cache_files():
    """Check if preprocessing cache files exist."""
    cache_dir = Path("./cache")
    if not cache_dir.exists():
        return False, []
    
    cache_files = list(cache_dir.glob("*.pkl"))
    return len(cache_files) > 0, cache_files

def check_plot_files():
    """Check generated plot files."""
    plots_dir = Path("./plots")
    if not plots_dir.exists():
        return []
    
    plot_files = list(plots_dir.glob("*.png"))
    return plot_files

def main():
    """Main monitoring function."""
    print("=" * 70)
    print("DHHO Influence Maximization - Progress Monitor")
    print("=" * 70)
    print()
    
    # Check if process is running
    print("1. Process Status:")
    process_count = check_python_processes()
    if process_count is None:
        print("   ⚠️  Could not check process status")
    elif process_count > 0:
        print(f"   ✅ Python processes running: {process_count}")
        print("   ⏳ Process is still active")
    else:
        print("   ❌ No Python processes found")
        print("   ✅ Process appears to be complete")
    print()
    
    # Check preprocessing cache
    print("2. Preprocessing Status:")
    has_cache, cache_files = check_cache_files()
    if has_cache:
        print(f"   ✅ Preprocessing cache found ({len(cache_files)} files)")
        for cache_file in cache_files[:5]:  # Show first 5
            mtime = os.path.getmtime(cache_file)
            print(f"      - {cache_file.name} (modified: {datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M:%S')})")
        if len(cache_files) > 5:
            print(f"      ... and {len(cache_files) - 5} more files")
    else:
        print("   ⏳ No preprocessing cache found (preprocessing may be in progress)")
    print()
    
    # Check results file
    print("3. Results Status:")
    completed_runs, last_modified = check_results_file()
    if completed_runs is None:
        print("   ⏳ No results file found yet")
    else:
        expected_runs = check_expected_runs()
        print(f"   ✅ Results file exists")
        print(f"   📊 Completed runs: {completed_runs} / {expected_runs}")
        if completed_runs >= expected_runs:
            print("   ✅ All expected runs completed!")
        else:
            progress_pct = (completed_runs / expected_runs) * 100
            print(f"   ⏳ Progress: {progress_pct:.1f}%")
        
        if last_modified:
            time_diff = datetime.now() - last_modified
            if time_diff.total_seconds() < 60:
                print(f"   🕐 Last update: {int(time_diff.total_seconds())} seconds ago")
            elif time_diff.total_seconds() < 3600:
                print(f"   🕐 Last update: {int(time_diff.total_seconds() / 60)} minutes ago")
            else:
                print(f"   🕐 Last update: {int(time_diff.total_seconds() / 3600)} hours ago")
            print(f"   📅 Last modified: {last_modified.strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Check plot files
    print("4. Visualization Status:")
    plot_files = check_plot_files()
    if plot_files:
        print(f"   ✅ Found {len(plot_files)} plot files:")
        for plot_file in sorted(plot_files)[:10]:  # Show first 10
            mtime = os.path.getmtime(plot_file)
            print(f"      - {plot_file.name} ({datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M:%S')})")
        if len(plot_files) > 10:
            print(f"      ... and {len(plot_files) - 10} more files")
    else:
        print("   ⏳ No plot files found yet")
    print()
    
    # Overall status
    print("=" * 70)
    print("Overall Status:")
    if completed_runs and completed_runs >= check_expected_runs():
        if process_count == 0:
            print("✅ PROCESS COMPLETE - All experiments finished!")
        else:
            print("⚠️  All runs complete but process still running (may be generating plots)")
    elif completed_runs and completed_runs > 0:
        print("⏳ PROCESS IN PROGRESS - Experiments running...")
    elif has_cache:
        print("⏳ PROCESS IN PROGRESS - Preprocessing complete, experiments starting...")
    else:
        print("⏳ PROCESS IN PROGRESS - Preprocessing phase...")
    print("=" * 70)
    
    # Recommendations
    print()
    print("Recommendations:")
    if process_count == 0 and completed_runs and completed_runs < check_expected_runs():
        print("⚠️  Process stopped before completion. Check for errors.")
    elif process_count > 0:
        print("💡 Process is running. Check back in a few minutes.")
        print("💡 You can run this script again with: python check_progress.py")
    elif completed_runs and completed_runs >= check_expected_runs():
        print("✅ All experiments complete! Check the results/ and plots/ directories.")
    print()

if __name__ == "__main__":
    main()

