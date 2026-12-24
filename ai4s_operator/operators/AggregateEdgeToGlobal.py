"""
AggregateEdgeToGlobal operator (MindScience MindChem.matformer).

Batched crystal graph edge-to-global readout pooling: aggregates edge embeddings
from multiple crystal structures in a batch into graph-level global descriptors
using sum, mean, and attention-gated pooling.
"""

from __future__ import annotations

import torch
import torch.nn as nn

PROFILES = {
    "batch_medium": {
        "num_graphs": 64,
        "num_edges": 12288,
        "edge_dim": 128,
        "out_dim": 128,
    },
    "batch_large": {
        "num_graphs": 128,
        "num_edges": 24576,
        "edge_dim": 192,
        "out_dim": 192,
    },
}

DEFAULT_PROFILE = "batch_medium"


def get_profile(profile_name: str | None = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {list(PROFILES)}")
    return dict(PROFILES[name])


def get_init_inputs(profile_name: str | None = None) -> list:
    cfg = get_profile(profile_name)
    return [cfg["edge_dim"], cfg["out_dim"], cfg["num_graphs"]]


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)

    edge_attr = torch.randn(cfg["num_edges"], cfg["edge_dim"], generator=gen, dtype=torch.float32)
    edge_batch = torch.randint(0, cfg["num_graphs"], (cfg["num_edges"],), generator=gen, dtype=torch.int64)
    return [edge_attr, edge_batch]


class Model(nn.Module):
    def __init__(self, edge_dim: int = 128, out_dim: int = 128, num_graphs: int = 64) -> None:
        super().__init__()
        self.edge_dim = edge_dim
        self.out_dim = out_dim
        self.num_graphs = int(num_graphs)
        self.gate = nn.Linear(edge_dim, 1)
        self.out_proj = nn.Linear(3 * edge_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(
        self,
        edge_attr: torch.Tensor,
        edge_batch: torch.Tensor,
    ) -> torch.Tensor:
        g_sum = edge_attr.new_zeros((self.num_graphs, self.edge_dim))
        g_sum.index_add_(0, edge_batch, edge_attr)

        ones = edge_attr.new_ones((edge_batch.shape[0], 1))
        counts = edge_attr.new_zeros((self.num_graphs, 1))
        counts.index_add_(0, edge_batch, ones)
        g_mean = g_sum / counts.clamp_min(1.0)

        w = torch.sigmoid(self.gate(edge_attr)) + 1e-4
        g_wsum = edge_attr.new_zeros((self.num_graphs, self.edge_dim))
        g_wsum.index_add_(0, edge_batch, edge_attr * w)
        w_denom = edge_attr.new_zeros((self.num_graphs, 1))
        w_denom.index_add_(0, edge_batch, w)
        g_attn = g_wsum / w_denom.clamp_min(1e-6)

        fused = torch.cat([g_sum * 0.01, g_mean, g_attn], dim=-1)
        return self.norm(self.out_proj(fused)).contiguous()
