"""GraphTransformerConv attention and aggregation for a weather-model graph.

Source: https://github.com/ecmwf/anemoi-models/blob/ffdf35de84df9780e2e007879983253cbf472b8f/src/anemoi/models/layers/conv.py#L90-L131
Benchmark: https://github.com/DeepLink-org/AIChipBenchmark/blob/254fe1067b9437044b5642d547bc78eb3305b2ee/ai4s_operator/operators/GraphTransformerConv.py

The benchmark uses synthetic graphs. Edge attributes, when supplied, are
already projected to the attention heads.
"""

from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def edge_softmax(scores: Tensor, target: Tensor, num_nodes: int) -> Tensor:
    index = target[:, None].expand_as(scores)
    peak = scores.new_full((num_nodes, scores.shape[1]), -torch.inf)
    peak.scatter_reduce_(0, index, scores.detach(), reduce="amax", include_self=True)
    numerator = (scores - peak[target]).exp()
    denominator = scores.new_zeros(peak.shape).index_add(0, target, numerator)
    return numerator / denominator[target]


def graph_transformer_conv(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    edge_index: Tensor,
    edge_attr: Optional[Tensor] = None,
    dropout_p: float = 0.0,
) -> Tensor:
    """Aggregate source K/V for each destination Q, with one softmax per destination."""
    src, dst = edge_index
    edge_key = key[src]
    edge_value = value[src]
    if edge_attr is not None:
        edge_key = edge_key + edge_attr
        edge_value = edge_value + edge_attr

    scores = (query[dst] * edge_key).sum(dim=-1) / query.shape[-1] ** 0.5
    alpha = edge_softmax(scores, dst, query.shape[0])
    if dropout_p > 0.0:
        alpha = F.dropout(alpha, p=dropout_p, training=True)

    weighted_value = edge_value * alpha.unsqueeze(-1)
    return weighted_value.new_zeros(query.shape).index_add(0, dst, weighted_value)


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
        self.lin_query = nn.Linear(in_channels, out_channels, bias=False)
        self.lin_key = nn.Linear(in_channels, out_channels, bias=False)
        self.lin_value = nn.Linear(in_channels, out_channels, bias=False)

    def forward(
        self, x: Tensor, edge_index: Tensor, edge_attr: Optional[Tensor] = None
    ) -> Tensor:
        """Map [nodes, in_channels] to [nodes, out_channels].

        edge_index has shape [2, edges] with source and destination rows.
        edge_attr, if supplied, has shape [edges, heads, head_dim].
        """
        query = self.lin_query(x).unflatten(-1, (self.heads, self.head_dim))
        key = self.lin_key(x).unflatten(-1, (self.heads, self.head_dim))
        value = self.lin_value(x).unflatten(-1, (self.heads, self.head_dim))
        out = graph_transformer_conv(
            query,
            key,
            value,
            edge_index,
            edge_attr=edge_attr,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return out.flatten(1)


NUM_NODES = 2621
NUM_EDGES = 15726
IN_CHANNELS = 128
OUT_CHANNELS = 128
NUM_HEADS = 8

PROFILES = {
    "weather-2621": {"nodes": NUM_NODES, "edges": NUM_EDGES},
    "small-512": {"nodes": 512, "edges": 3072},
    "small-512-edge-attr": {"nodes": 512, "edges": 3072, "edge_attr": True},
}
DEFAULT_PROFILE = "weather-2621"


def get_inputs(profile_name=None):
    profile = PROFILES[DEFAULT_PROFILE if profile_name is None else profile_name]
    rng = torch.Generator().manual_seed(42)
    n = profile["nodes"]
    x = torch.randn(n, IN_CHANNELS, generator=rng)
    edge_index = torch.randint(n, (2, profile["edges"]), generator=rng)
    if profile.get("edge_attr"):
        edge_attr = torch.randn(
            profile["edges"], NUM_HEADS, OUT_CHANNELS // NUM_HEADS, generator=rng
        )
        return [x, edge_index, edge_attr]
    return [x, edge_index]


def get_init_inputs(profile_name=None):
    return [IN_CHANNELS, OUT_CHANNELS, NUM_HEADS, 0.0]
