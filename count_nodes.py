"""Count nodes in the full Twitter dataset."""
from pathlib import Path

def count_nodes_in_dataset(filepath="twitter_combined.txt"):
    """Count unique nodes in the Twitter dataset."""
    nodes = set()
    edge_count = 0
    
    filepath = Path(filepath)
    if not filepath.exists():
        print(f"File not found: {filepath}")
        return
    
    print(f"Reading dataset from: {filepath}")
    print("This may take a few minutes for large datasets...")
    
    with filepath.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            
            parts = line.split()
            if len(parts) >= 2:
                try:
                    u, v = int(parts[0]), int(parts[1])
                    nodes.add(u)
                    nodes.add(v)
                    edge_count += 1
                    
                    if edge_count % 100000 == 0:
                        print(f"Processed {edge_count:,} edges, found {len(nodes):,} unique nodes so far...")
                except ValueError:
                    continue
    
    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)
    print(f"Total unique nodes: {len(nodes):,}")
    print(f"Total edges: {edge_count:,}")
    if nodes:
        print(f"Node ID range: {min(nodes):,} to {max(nodes):,}")
    print("="*60)

if __name__ == "__main__":
    count_nodes_in_dataset()

