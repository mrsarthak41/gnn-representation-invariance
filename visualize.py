import matplotlib.pyplot as plt

def plot_invariance_results(noise_levels, gnn_scores, spectral_scores):
    """
    Generates a professional plot comparing the invariance of GNNs vs Spectral methods.
    """
    plt.figure(figsize=(10, 6))
    
    # Plot formatting
    plt.plot(noise_levels, gnn_scores, marker='o', linewidth=2, label='GNN Latent Embeddings', color='#1f77b4')
    plt.plot(noise_levels, spectral_scores, marker='s', linewidth=2, label='Eigenvector Centrality', color='#d62728', linestyle='--')
    
    plt.title('Representation Invariance under Structural Noise', fontsize=14, pad=15)
    plt.xlabel('Structural Noise (Edge Dropout Percentage)', fontsize=12)
    plt.ylabel('Cosine Similarity (Invariance Score)', fontsize=12)
    
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(fontsize=12, loc='lower left')
    plt.tight_layout()
    
    # Save the plot for the GitHub repo
    plt.savefig('invariance_comparison.png', dpi=300)
    plt.show()