import torch
import torch.nn.functional as F
from graph_noise import GraphDataHandler
from spectral_baseline import SpectralBaseline
from gcn_model import initialize_gcn
from visualize import plot_invariance_results

def calculate_cosine_similarity(vec1, vec2):
    """Computes mean cosine similarity between two sets of vectors."""
    if vec1.dim() == 1:
        # For 1D Centrality vectors
        return F.cosine_similarity(vec1.unsqueeze(0), vec2.unsqueeze(0)).item()
    else:
        # For 2D Embedding matrices (mean similarity across all nodes)
        return F.cosine_similarity(vec1, vec2, dim=1).mean().item()

def main():
    print("Initializing Data and Models...")
    handler = GraphDataHandler()
    base_data = handler.get_base_graph()
    num_nodes = base_data.num_nodes
    
    # 1. Establish Baselines
    spectral = SpectralBaseline(num_nodes)
    base_nx_graph = handler.get_networkx_graph(base_data.edge_index, num_nodes)
    base_centrality = spectral.compute_centrality_vector(base_nx_graph)
    
    model = initialize_gcn(base_data)
    with torch.no_grad():
        base_embeddings = model(base_data.x, base_data.edge_index)
        
    # 2. Evaluation Loop
    noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    gnn_invariance_scores = []
    spectral_invariance_scores = []
    
    print("Evaluating structural noise degradation...")
    for drop_prob in noise_levels:
        # We run multiple trials per noise level to average out stochasticity
        trials = 10
        gnn_sim_trial, spec_sim_trial = 0.0, 0.0
        
        for _ in range(trials):
            noisy_edge_index = handler.inject_noise(drop_prob)
            
            # Evaluate Spectral Degradation
            noisy_nx_graph = handler.get_networkx_graph(noisy_edge_index, num_nodes)
            noisy_centrality = spectral.compute_centrality_vector(noisy_nx_graph)
            spec_sim_trial += calculate_cosine_similarity(base_centrality, noisy_centrality)
            
            # Evaluate GNN Degradation (Frozen weights, noisy topology)
            with torch.no_grad():
                noisy_embeddings = model(base_data.x, noisy_edge_index)
            gnn_sim_trial += calculate_cosine_similarity(base_embeddings, noisy_embeddings)
            
        gnn_invariance_scores.append(gnn_sim_trial / trials)
        spectral_invariance_scores.append(spec_sim_trial / trials)
        print(f"Noise: {drop_prob*100:02.0f}% | GNN Invariance: {gnn_invariance_scores[-1]:.4f} | Spectral Invariance: {spectral_invariance_scores[-1]:.4f}")

    # 3. Visualize Results
    print("Generating visualization...")
    plot_invariance_results(noise_levels, gnn_invariance_scores, spectral_invariance_scores)
    print("Done. Pipeline executed successfully.")

if __name__ == "__main__":
    main()