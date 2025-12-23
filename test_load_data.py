"""Test script to load and verify Twitter dataset preprocessing."""

from pathlib import Path
from data_preprocessing import load_and_preprocess_graph

def main():
    """Test loading the Twitter dataset."""
    filepath = Path("twitter_combined.txt")
    
    print("Loading Twitter SNAP dataset...")
    print(f"File exists: {filepath.exists()}")
    print(f"File size: {filepath.stat().st_size / (1024*1024):.2f} MB\n")
    
    try:
        preprocessed = load_and_preprocess_graph(filepath)
        
        print("\n" + "="*60)
        print("PREPROCESSING COMPLETE")
        print("="*60)
        print(f"\nNodes: {preprocessed.graph.number_of_nodes():,}")
        print(f"Edges: {preprocessed.graph.number_of_edges():,}")
        print(f"\nStatistics:")
        for key, value in preprocessed.stats.items():
            if isinstance(value, bool):
                print(f"  {key}: {value}")
            elif isinstance(value, float):
                print(f"  {key}: {value:.6f}")
            else:
                print(f"  {key}: {value:,}")
        
        print(f"\nCentrality metrics computed: {list(preprocessed.centrality.keys())}")
        print("\nSample nodes and their degree centrality:")
        degree_centrality = preprocessed.centrality.get("degree", {})
        sample_nodes = list(degree_centrality.keys())[:5]
        for node in sample_nodes:
            print(f"  Node {node}: degree centrality = {degree_centrality[node]:.6f}")
            
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

