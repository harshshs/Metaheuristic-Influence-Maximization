"""Monitor preprocessing progress for full dataset."""
from pathlib import Path
from datetime import datetime
import os

def check_preprocessing_status():
    """Check preprocessing cache files and their timestamps."""
    cache_dir = Path("./cache")
    
    print("=" * 70)
    print("Preprocessing Status Monitor")
    print("=" * 70)
    print()
    
    if not cache_dir.exists():
        print("⏳ Cache directory not created yet - preprocessing starting...")
        return
    
    cache_files = {
        "degree_centrality.pkl": "Degree Centrality",
        "closeness_centrality.pkl": "Closeness Centrality",
        "betweenness_centrality.pkl": "Betweenness Centrality"
    }
    
    print("Cache Files Status:")
    print("-" * 70)
    
    all_complete = True
    for filename, description in cache_files.items():
        filepath = cache_dir / filename
        if filepath.exists():
            mtime = os.path.getmtime(filepath)
            size_mb = filepath.stat().st_size / (1024 * 1024)
            last_modified = datetime.fromtimestamp(mtime)
            time_diff = datetime.now() - last_modified
            
            status = "✅"
            if time_diff.total_seconds() < 300:  # Updated in last 5 minutes
                status = "🔄"
            
            print(f"{status} {description:25s} | Size: {size_mb:6.2f} MB | Modified: {last_modified.strftime('%Y-%m-%d %H:%M:%S')}")
        else:
            print(f"⏳ {description:25s} | Not created yet")
            all_complete = False
    
    print("-" * 70)
    
    if all_complete:
        print("\n✅ All preprocessing cache files exist!")
        print("   Preprocessing appears to be complete.")
        print("   Experiments should be starting or running now.")
    else:
        print("\n⏳ Preprocessing still in progress...")
        print("   Check back in a few minutes.")
    
    print("\n" + "=" * 70)
    print("\nTo check overall experiment progress, run:")
    print("  python status.py")
    print("  python check_progress.py")

if __name__ == "__main__":
    check_preprocessing_status()

