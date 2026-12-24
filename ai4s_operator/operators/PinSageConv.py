"""
PinSageConv operator (PGL nn.conv PinSage).

Importance-weighted random-walk neighborhood aggregation followed by self-node
concatenation, nonlinear projection, and L2 normalization.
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
        "hidden_channels": 128,
        "out_channels": 128,
    },
    "graph_large": {
        "num_nodes": 4096,
        "num_edges": 32768,
        "in_channels": 192,
        "hidden_channels": 192,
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
    return [cfg["in_channels"], cfg["hidden_channels"], cfg["out_channels"]]


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)

    x = torch.randn(cfg["num_nodes"], cfg["in_channels"], generator=gen, dtype=torch.float32)
    edge_src = torch.randint(0, cfg["num_nodes"], (cfg["num_edges"],), generator=gen, dtype=torch.int64)
    edge_dst = torch.randint(0, cfg["num_nodes"], (cfg["num_edges"],), generator=gen, dtype=torch.int64)
    edge_weight = torch.rand(cfg["num_edges"], generator=gen, dtype=torch.float32) + 0.1
    return [x, edge_src, edge_dst, edge_weight]


class Model(nn.Module):
    def __init__(
        self,
        in_channels: int = 128,
        hidden_channels: int = 128,
        out_channels: int = 128,
    ) -> None:
        super().__init__()
        self.nbr_linear = nn.Linear(in_channels, hidden_channels)
        self.out_linear = nn.Linear(in_channels + hidden_channels, out_channels)

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(
        self,
        x: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> torch.Tensor:
        num_nodes = x.shape[0]
        h_nbr = F.relu(self.nbr_linear(x))
        w = edge_weight.clamp_min(1e-6)

        weighted_msg = h_nbr[edge_src] * w.unsqueeze(-1)
        agg = h_nbr.new_zeros((num_nodes, h_nbr.shape[-1]))
        agg.index_add_(0, edge_dst, weighted_msg)

        w_sum = x.new_zeros((num_nodes,))
        w_sum.index_add_(0, edge_dst, w)
        agg = agg / w_sum.clamp_min(1e-6).unsqueeze(-1)

        combined = torch.cat([x, agg], dim=-1)
        out = F.relu(self.out_linear(combined))
        out = out / torch.sqrt((out * out).sum(dim=-1, keepdim=True) + 1e-12)
        return out.contiguous()
