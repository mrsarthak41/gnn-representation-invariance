import torch
from torch_geometric.datasets import KarateClub
from torch_geometric.utils import dropout_adj, to_networkx
import networkx as nx

class GraphDataHandler:
    def __init__(self):
        """Initializes the Zachary Karate Club dataset."""
        self.dataset = KarateClub()
        self.data = self.dataset[0]
        
    def get_base_graph(self):
        """Returns the unmodified PyG data object."""
        return self.data

    def get_networkx_graph(self, edge_index, num_nodes):
        """Converts PyG edge_index to a NetworkX undirected graph."""
        # Create a temporary PyG data object for conversion
        from torch_geometric.data import Data
        temp_data = Data(edge_index=edge_index, num_nodes=num_nodes)
        return to_networkx(temp_data, to_undirected=True)

    def inject_noise(self, drop_prob=0.1):
        """
        Injects structural noise by randomly dropping edges.
        Args:
            drop_prob (float): Probability of dropping an edge.
        Returns:
            noisy_edge_index (Tensor): The perturbed edge index.
        """
        noisy_edge_index, _ = dropout_adj(
            self.data.edge_index, 
            p=drop_prob, 
            force_undirected=True,
            num_nodes=self.data.num_nodes,
            training=True # Forces dropout evaluation
        )
        return noisy_edge_index