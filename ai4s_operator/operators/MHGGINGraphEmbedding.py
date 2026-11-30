"""
MHGGINGraphEmbedding - molecular hypergraph GIN message passing and graph
embedding aggregation for MHG-GED.

Static source:
  IBM/materials
  models/mhg_model/models/mhgvae.py:36-52, 190-207, 211-274, 850-858

Deviation:
  The original implementation uses torch_geometric MessagePassing and
  global_add_pool. This standalone sample rewrites those reductions with
  torch.index_add so it only depends on torch.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureEmbedding(nn.Module):
    def __init__(self, input_dims, embedded_dim):
        super().__init__()
        self.embedding_list = nn.ModuleList([nn.Embedding(dim, embedded_dim) for dim in input_dims])

    def forward(self, x):
        output = 0
        for i, embedding in enumerate(self.embedding_list):
            output = output + embedding(x[:, i].long())
        return output


class NodeMLP(nn.Module):
    def __init__(self, input_size, output_size, hidden_size):
        super().__init__()
        self.lin1 = nn.Linear(input_size, hidden_size)
        self.norm = nn.BatchNorm1d(hidden_size)
        self.lin2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        return self.lin2(F.relu(self.norm(self.lin1(x))))


def global_add_pool(x, batch, num_graphs):
    out = torch.zeros(num_graphs, x.size(-1), device=x.device, dtype=x.dtype)
    return out.index_add(0, batch, x)


def gin_layer_core(x, edge_index, edge_attr, edge_embedding, node_mlp, eps):
    src, dst = edge_index
    messages = F.relu(x[src] + edge_embedding(edge_attr))
    aggregated = torch.zeros_like(x)
    aggregated.index_add_(0, dst, messages)
    return node_mlp(F.relu((1.0 + eps) * x + aggregated))


def mhg_gin_graph_embedding_core(x, edge_index, edge_attr, batch, atom_embedding, edge_embeddings, node_mlps, eps_values, dropout_p):
    num_graphs = int(batch.max().item()) + 1
    x = atom_embedding(x.float().long())
    hlist = [global_add_pool(x, batch, num_graphs)]

    for edge_embedding, node_mlp, eps in zip(edge_embeddings, node_mlps, eps_values):
        x = gin_layer_core(x, edge_index, edge_attr.long(), edge_embedding, node_mlp, eps)
        x = F.dropout(F.relu(x), p=dropout_p, training=False)
        hlist.append(global_add_pool(x, batch, num_graphs))

    return torch.cat(hlist, dim=1)


class Model(nn.Module):
    def __init__(
        self,
        atom_feature_dims=(16, 8, 8, 8),
        edge_feature_dims=(8, 6, 4),
        hidden_channels=64,
        proximity_size=3,
        dropout=0.1,
    ):
        super().__init__()
        self.dropout = dropout
        self.atom_embedding = FeatureEmbedding(atom_feature_dims, hidden_channels)
        self.edge_embeddings = nn.ModuleList(
            [FeatureEmbedding(edge_feature_dims, hidden_channels) for _ in range(proximity_size)]
        )
        self.node_mlps = nn.ModuleList(
            [NodeMLP(hidden_channels, hidden_channels, hidden_channels * 2) for _ in range(proximity_size)]
        )
        self.eps_values = nn.ParameterList([nn.Parameter(torch.zeros(())) for _ in range(proximity_size)])

    def forward(self, x, edge_index, edge_attr, batch):
        return mhg_gin_graph_embedding_core(
            x,
            edge_index,
            edge_attr,
            batch,
            self.atom_embedding,
            self.edge_embeddings,
            self.node_mlps,
            self.eps_values,
            self.dropout,
        )


def get_inputs():
    torch.manual_seed(42)
    num_nodes, num_edges, num_graphs = 160, 480, 8
    x = torch.stack(
        [
            torch.randint(0, 16, (num_nodes,)),
            torch.randint(0, 8, (num_nodes,)),
            torch.randint(0, 8, (num_nodes,)),
            torch.randint(0, 8, (num_nodes,)),
        ],
        dim=1,
    )
    src = torch.randint(0, num_nodes, (num_edges,), dtype=torch.long)
    dst = torch.randint(0, num_nodes, (num_edges,), dtype=torch.long)
    edge_index = torch.stack([src, dst], dim=0)
    edge_attr = torch.stack(
        [
            torch.randint(0, 8, (num_edges,)),
            torch.randint(0, 6, (num_edges,)),
            torch.randint(0, 4, (num_edges,)),
        ],
        dim=1,
    )
    batch = torch.arange(num_nodes, dtype=torch.long) % num_graphs
    return [x, edge_index, edge_attr, batch]


def get_init_inputs():
    return []
