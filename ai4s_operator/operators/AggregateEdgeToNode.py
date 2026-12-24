"""
AggregateEdgeToNode operator (MindScience MindChem.matformer).

Multi-mode crystal graph edge-to-node scatter aggregation combining unnormalized
sum, degree-normalized mean, and attention-gated weighted mean onto destination
atoms followed by a projection layer.
"""

from __future__ import annotations

import torch
import torch.nn as nn

PROFILES = {
    "crystal_medium": {
        "num_nodes": 1024,
        "num_edges": 12288,
        "edge_dim": 128,
        "out_dim": 128,
    },
    "crystal_large": {
        "num_nodes": 2048,
        "num_edges": 24576,
        "edge_dim": 192,
        "out_dim": 192,
    },
}

DEFAULT_PROFILE = "crystal_medium"


def get_profile(profile_name: str | None = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {list(PROFILES)}")
    return dict(PROFILES[name])


def get_init_inputs(profile_name: str | None = None) -> list:
    cfg = get_profile(profile_name)
    return [cfg["edge_dim"], cfg["out_dim"]]


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)

    edge_attr = torch.randn(cfg["num_edges"], cfg["edge_dim"], generator=gen, dtype=torch.float32)
    edge_dst = torch.randint(0, cfg["num_nodes"], (cfg["num_edges"],), generator=gen, dtype=torch.int64)
    node_dummy = torch.zeros(cfg["num_nodes"], 1, dtype=torch.float32)
    return [edge_attr, edge_dst, node_dummy]


class Model(nn.Module):
    def __init__(self, edge_dim: int = 128, out_dim: int = 128) -> None:
        super().__init__()
        self.edge_dim = edge_dim
        self.out_dim = out_dim
        self.gate = nn.Linear(edge_dim, 1)
        self.proj = nn.Linear(3 * edge_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(
        self,
        edge_attr: torch.Tensor,
        edge_dst: torch.Tensor,
        node_dummy: torch.Tensor,
    ) -> torch.Tensor:
        num_nodes = node_dummy.shape[0]

        agg_sum = edge_attr.new_zeros((num_nodes, self.edge_dim))
        agg_sum.index_add_(0, edge_dst, edge_attr)

        ones = edge_attr.new_ones((edge_dst.shape[0], 1))
        deg = edge_attr.new_zeros((num_nodes, 1))
        deg.index_add_(0, edge_dst, ones)
        agg_mean = agg_sum / deg.clamp_min(1.0)

        w = torch.sigmoid(self.gate(edge_attr)) + 1e-4
        agg_wsum = edge_attr.new_zeros((num_nodes, self.edge_dim))
        agg_wsum.index_add_(0, edge_dst, edge_attr * w)
        w_denom = edge_attr.new_zeros((num_nodes, 1))
        w_denom.index_add_(0, edge_dst, w)
        agg_gated = agg_wsum / w_denom.clamp_min(1e-6)

        fused = torch.cat([agg_sum * 0.1, agg_mean, agg_gated], dim=-1)
        return self.norm(self.proj(fused)).contiguous()
