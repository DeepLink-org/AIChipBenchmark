"""
NeighborEmbedding - Neighbor embedding layer for Equivariant Transformer.

From: [github](https://github.com/torchmd/torchmd-net) torchmdnet/models/utils.py:NeighborEmbedding

Core operation:
  1. Compute cosine cutoff on edge distances
  2. Project RBF features with Linear, multiply by cutoff
  3. Embed atom types for neighbor atoms
  4. Multiply neighbor embeddings by filtered RBF features
  5. Scatter aggregated messages to destination atoms
  6. Concatenate original features with neighbor embeddings
  7. Final Linear projection to combine

Notes:
  - Uses torch.index_add for scatter operation (replaces torch_scatter)
  - Removes self-loops (edge where source == destination)
  - All parameters are explicit in functional core
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def cosine_cutoff(distances: torch.Tensor, cutoff_lower: float = 0.0, cutoff_upper: float = 5.0) :
    """Cosine cutoff function."""
    if cutoff_lower > 0:
        cutoffs = 0.5 * (
            torch.cos(
                torch.pi * (
                    2 * (distances - cutoff_lower) / (cutoff_upper - cutoff_lower) + 1.0
                )
            )
            + 1.0
        )
        cutoffs = cutoffs * (distances < cutoff_upper)
        cutoffs = cutoffs * (distances > cutoff_lower)
    else:
        cutoffs = 0.5 * (torch.cos(distances * torch.pi / cutoff_upper) + 1.0)
        cutoffs = cutoffs * (distances < cutoff_upper)
    return cutoffs


def neighbor_embedding_forward(
    z: torch.Tensor,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    edge_attr: torch.Tensor,
    embedding_weight: torch.Tensor,
    embedding_bias: torch.Tensor,
    distance_proj_weight: torch.Tensor,
    distance_proj_bias: torch.Tensor,
    combine_weight: torch.Tensor,
    combine_bias: torch.Tensor,
    cutoff_lower: float = 0.0,
    cutoff_upper: float = 5.0,
    max_z: int = 100,
) :
    """
    Functional core of NeighborEmbedding.

    Args:
        z: Atomic numbers [N]
        x: Node features [N, hidden_channels]
        edge_index: Edge indices [2, num_edges]
        edge_weight: Edge distances [num_edges]
        edge_attr: RBF edge features [num_edges, num_rbf]
        embedding_weight/emb_bias: Embedding weights/bias [max_z, hidden]
        distance_proj_weight/bias: Distance projection weights/bias [num_rbf, hidden]
        combine_weight/bias: Combine projection weights/bias [2*hidden, hidden]
        cutoff_lower/cutoff_upper: Distance cutoff bounds

    Returns:
        x_neighbors: Combined node features [N, hidden_channels]
    """
    N = x.size(0)
    E = edge_weight.size(0)

    # Remove self-loops
    mask = edge_index[0] != edge_index[1]
    if not mask.all():
        edge_index = edge_index[:, mask]
        edge_weight = edge_weight[mask]
        edge_attr = edge_attr[mask]

    # Compute cosine cutoff
    C = cosine_cutoff(edge_weight, cutoff_lower, cutoff_upper)  # [E]

    # Project RBF features and apply cutoff
    W = F.linear(edge_attr, distance_proj_weight, distance_proj_bias)  # [E, hidden]
    W = W * C.view(-1, 1)  # [E, hidden]

    # Embed atom types for source atoms (neighbors)
    x_neighbors_emb = F.embedding(z, embedding_weight, padding_idx=None)  # [N, hidden]
    x_neighbors_emb_src = x_neighbors_emb.index_select(0, edge_index[1])  # [E, hidden]

    # Message: W * neighbor_embedding
    msg = W * x_neighbors_emb_src  # [E, hidden]

    # Scatter aggregated messages to destination atoms
    x_neighbors = torch.zeros(N, x.size(1), dtype=x.dtype, device=x.device)
    x_neighbors = x_neighbors.index_add(0, edge_index[0], msg)  # [N, hidden]

    # Concatenate original features with neighbor embeddings
    combined = torch.cat([x, x_neighbors], dim=-1)  # [N, 2*hidden]

    # Final combine projection
    x_neighbors_out = F.linear(combined, combine_weight, combine_bias)  # [N, hidden]

    return x_neighbors_out


class Model(nn.Module):
    r"""Neighbor embedding layer for Equivariant Transformer.

    From: Equivariant Transformers for Neural Network based Molecular Potentials; P. Tholke and G. de Fabritiis. ICLR 2022.
    """

    def __init__(
        self,
        hidden_channels: int,
        num_rbf: int,
        cutoff_lower: float,
        cutoff_upper: float,
        max_z: int = 100,
        dtype: torch.dtype = torch.float32,
    ):
        super(Model, self).__init__()
        self.embedding = nn.Embedding(max_z, hidden_channels, dtype=dtype)
        self.distance_proj = nn.Linear(num_rbf, hidden_channels, dtype=dtype)
        self.combine = nn.Linear(hidden_channels * 2, hidden_channels, dtype=dtype)
        self.cutoff_lower = cutoff_lower
        self.cutoff_upper = cutoff_upper

        self.reset_parameters()

    def reset_parameters(self):
        self.embedding.reset_parameters()
        nn.init.xavier_uniform_(self.distance_proj.weight)
        self.distance_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.combine.weight)
        self.combine.bias.data.fill_(0)

    def forward(self, z: torch.Tensor, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor, edge_attr: torch.Tensor) :
        """
        Args:
            z: Atomic numbers [N]
            x: Node features [N, hidden_channels]
            edge_index: Edge indices [2, num_edges]
            edge_weight: Edge distances [num_edges]
            edge_attr: RBF edge features [num_edges, num_rbf]

        Returns:
            x_neighbors: Combined node features [N, hidden_channels]
        """
        return neighbor_embedding_forward(
            z, x, edge_index, edge_weight, edge_attr,
            self.embedding.weight, None,
            self.distance_proj.weight, self.distance_proj.bias,
            self.combine.weight, self.combine.bias,
            self.cutoff_lower, self.cutoff_upper,
            self.embedding.num_embeddings,
        )

    def __repr__(self):
        return f"Model(hidden_channels={self.embedding.embedding_dim}, num_rbf={self.distance_proj.out_features})"


# Hyperparameters & Data Generation
B = 64
H = 128
num_rbf = 50

def get_inputs():
    torch.manual_seed(42)
    N = B
    E = N * 32
    z = torch.randint(0, 100, (N,), dtype=torch.long)
    x = torch.randn(N, H)
    edge_index = torch.randint(0, N, (2, E), dtype=torch.long)
    edge_weight = torch.rand(E) * 4.0 + 0.5
    edge_attr = torch.rand(E, num_rbf)
    return [z, x, edge_index, edge_weight, edge_attr]

def get_init_inputs():
    return [H, num_rbf, 0.0, 5.0, 100, torch.float32]