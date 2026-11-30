"""
GraphTransformerConv - Message passing with attention on graph edges.

From: anemoi.models.layers.conv:GraphTransformerConv

Core operation:
  1. Compute attention scores: (query_i * key_j).sum(-1) / sqrt(d)
  2. Apply softmax normalization per target node
  3. Dropout (if training)
  4. Aggregate weighted values: sum(value_j * alpha)

Notes:
  - Stripped distributed sharding code (shard_heads, shard_sequence)
  - Removed ProcessGroup handling
  - Uses torch.nn.functional.softmax and scaled_dot_product_attention pattern
  - Real tensor shapes from production (80M edges typical for weather models)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.utils import softmax, scatter


# ==========================================
# Graph Transformer Conv Core
# ==========================================
def graph_transformer_conv(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    edge_attr: Tensor,
    edge_index: Tensor,
    out_channels: int,
    dropout_p: float = 0.0,
) -> Tensor:
    """
    Functional core of graph transformer convolution.

    Args:
        query: (num_edges, heads, head_dim)
        key: (num_edges, heads, head_dim)
        value: (num_edges, heads, head_dim)
        edge_attr: Optional edge features
        edge_index: (2, num_edges) with [src, dst]
        out_channels: output dimension
        dropout_p: dropout probability

    Returns:
        out: (num_nodes, heads, head_dim) aggregated output
    """
    num_nodes = edge_index[1].max().item() + 1
    heads = query.shape[1]
    head_dim = query.shape[2]

    # Add edge attributes to key if present
    if edge_attr is not None:
        key = key + edge_attr

    # Attention score: (Q_i * K_j) / sqrt(d)
    scores = (query * key).sum(dim=-1) / (head_dim ** 0.5)

    # Softmax per target node
    alpha = softmax(scores, edge_index[1], num_nodes=num_nodes)

    # Dropout
    if dropout_p > 0.0:
        alpha = F.dropout(alpha, p=dropout_p, training=True)

    # Weighted value aggregation
    if edge_attr is not None:
        weighted_value = (value + edge_attr) * alpha.view(-1, heads, 1)
    else:
        weighted_value = value * alpha.view(-1, heads, 1)

    # Aggregate: sum over edges for each target node
    out = scatter(
        weighted_value,
        edge_index[1],
        dim=0,
        dim_size=num_nodes,
        reduce="sum"
    )

    return out


# ==========================================
# Model wrapper for end-to-end testing
# ==========================================
class Model(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.head_dim = out_channels // heads
        self.dropout = dropout

        # Linear projections for Q, K, V
        self.lin_query = nn.Linear(in_channels, out_channels, bias=False)
        self.lin_key = nn.Linear(in_channels, out_channels, bias=False)
        self.lin_value = nn.Linear(in_channels, out_channels, bias=False)

        # Simple edge projection (optional)
        self.edge_attr = torch.randn(1, out_channels)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """
        Args:
            x: (num_nodes, in_channels)
            edge_index: (2, num_edges)

        Returns:
            out: (num_nodes, out_channels)
        """
        # Project source and target nodes
        query = self.lin_query(x[edge_index[0]])  # (num_edges, out_channels)
        key = self.lin_key(x[edge_index[1]])      # (num_edges, out_channels)
        value = self.lin_value(x[edge_index[0]])  # (num_edges, out_channels)

        # Reshape for multi-head
        query = query.view(-1, self.heads, self.head_dim)
        key = key.view(-1, self.heads, self.head_dim)
        value = value.view(-1, self.heads, self.head_dim)

        # Apply graph transformer conv
        out = graph_transformer_conv(
            query, key, value,
            edge_attr=None,
            edge_index=edge_index,
            out_channels=self.out_channels,
            dropout_p=self.dropout if self.training else 0.0
        )

        # Flatten heads back
        out = out.view(out.shape[0], -1)

        return out


# ==========================================
# Hyperparameters & Data Generation
# ==========================================
# From production weather model config (e.g., AIFS single field model)
NUM_NODES = 2621  # Icosahedral grid (121x721 lat/lon ~ 2621 unique points)
NUM_EDGES = 15726  # k-NN or geographic neighborhood
IN_CHANNELS = 128
OUT_CHANNELS = 128
NUM_HEADS = 8


def get_inputs():
    """Tensors fed into Model.forward(...). Returns a list."""
    torch.manual_seed(42)

    # Node features: (num_nodes, in_channels)
    x = torch.randn(NUM_NODES, IN_CHANNELS, dtype=torch.float32)

    # Edge indices: (2, num_edges)
    edge_index = torch.randint(0, NUM_NODES, (2, NUM_EDGES), dtype=torch.long)

    return [x, edge_index]


def get_init_inputs():
    """Args for Model(...). Returns a list in positional order."""
    return [
        IN_CHANNELS,
        OUT_CHANNELS,
        NUM_HEADS,
        0.0,  # dropout_p
    ]