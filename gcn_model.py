import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class GCNEncoder(torch.nn.Module):
    def __init__(self, num_features, hidden_dim, embedding_dim):
        super(GCNEncoder, self).__init__()
        self.conv1 = GCNConv(num_features, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, embedding_dim)

    def forward(self, x, edge_index):
        # First layer with ReLU
        h1 = self.conv1(x, edge_index)
        h1 = F.relu(h1)
        
        # Second layer outputs the latent embedding (State Abstraction)
        embeddings = self.conv2(h1, edge_index)
        return embeddings

def initialize_gcn(data, hidden_dim=16, embedding_dim=8):
    """
    Initializes and lightly trains the GCN to establish meaningful 
    base embeddings before testing for noise invariance.
    """
    model = GCNEncoder(data.num_features, hidden_dim, embedding_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    
    # Train purely for link prediction / node reconstruction logic conceptually, 
    # but here we use node labels just to shape the latent space.
    model.train()
    for epoch in range(50):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        # Dummy loss to shape features (e.g., separating communities)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        
    model.eval()
    return model