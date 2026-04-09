import networkx as nx
import torch

class SpectralBaseline:
    def __init__(self, num_nodes):
        self.num_nodes = num_nodes

    def compute_centrality_vector(self, nx_graph):
        """
        Computes Eigenvector Centrality and returns it as a PyTorch tensor.
        Handles convergence errors gracefully.
        """
        try:
            centrality_dict = nx.eigenvector_centrality(nx_graph, max_iter=1000)
        except nx.PowerIterationFailedConvergence:
            # Fallback to degree centrality if eigensolver fails on heavily perturbed graphs
            centrality_dict = nx.degree_centrality(nx_graph)
            
        # Ensure ordered mapping to tensor
        centrality_tensor = torch.tensor(
            [centrality_dict.get(i, 0.0) for i in range(self.num_nodes)], 
            dtype=torch.float
        )
        
        # L2 Normalize the vector to allow for fair Cosine Similarity comparison
        centrality_tensor = centrality_tensor / torch.norm(centrality_tensor, p=2)
        return centrality_tensor