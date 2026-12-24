"""
NGCFConv operator (PGL nn.conv Neural Graph Collaborative Filtering).

Performs bi-interaction message passing over a graph:
    e_i' = LeakyReLU(W_1 e_i + sum_{j in N(i)} (1 / sqrt(|N(i)| |N(j)|)) *
           (W_1 e_j + W_2 (e_i * e_j)))
followed by optional L2 embedding normalization.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

PROFILES = {
    "graph_medium": {
        "num_nodes": 2048,
        "num_edges": 16384,
        "in_channels": 128,
        "out_channels": 128,
    },
    "graph_large": {
        "num_nodes": 4096,
        "num_edges": 32768,
        "in_channels": 192,
        "out_channels": 192,
    },
}

DEFAULT_PROFILE = "graph_medium"


def get_profile(profile_name: str | None = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {list(PROFILES)}")
    return dict(PROFILES[name])


def get_init_inputs(profile_name: str | None = None) -> list:
    cfg = get_profile(profile_name)
    return [cfg["in_channels"], cfg["out_channels"]]


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)

    x = torch.randn(cfg["num_nodes"], cfg["in_channels"], generator=gen, dtype=torch.float32)
    edge_src = torch.randint(0, cfg["num_nodes"], (cfg["num_edges"],), generator=gen, dtype=torch.int64)
    edge_dst = torch.randint(0, cfg["num_nodes"], (cfg["num_edges"],), generator=gen, dtype=torch.int64)
    return [x, edge_src, edge_dst]


class Model(nn.Module):
    def __init__(self, in_channels: int = 128, out_channels: int = 128) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.linear_sum = nn.Linear(in_channels, out_channels)
        self.linear_bi = nn.Linear(in_channels, out_channels)

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(
        self,
        x: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
    ) -> torch.Tensor:
        num_nodes = x.shape[0]
        ones = x.new_ones((edge_src.shape[0],))
        deg_src = x.new_zeros((num_nodes,))
        deg_dst = x.new_zeros((num_nodes,))
        deg_src.index_add_(0, edge_src, ones)
        deg_dst.index_add_(0, edge_dst, ones)

        norm = (deg_src[edge_src] * deg_dst[edge_dst]).clamp_min(1.0).rsqrt()

        self_proj = self.linear_sum(x)
        sum_msg = self_proj[edge_src]
        bi_msg = self.linear_bi(x[edge_dst] * x[edge_src])
        edge_msg = (sum_msg + bi_msg) * norm.unsqueeze(-1)

        agg = self_proj.new_zeros((num_nodes, self.out_channels))
        agg.index_add_(0, edge_dst, edge_msg)

        out = F.leaky_relu(self_proj + agg, negative_slope=0.2)
        out = out / torch.sqrt((out * out).sum(dim=-1, keepdim=True) + 1e-12)
        return out.contiguous()
