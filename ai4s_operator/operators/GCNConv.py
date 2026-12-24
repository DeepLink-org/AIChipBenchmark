"""
GCNConv operator (MindScience | PGL gnn_ops).

Kipf & Welling symmetric normalized spectral graph convolution with self-loops:
    H' = D_tilde^{-1/2} A_tilde D_tilde^{-1/2} X W + b.
"""

from __future__ import annotations

import torch
import torch.nn as nn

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
        "in_channels": 256,
        "out_channels": 256,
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
        self.linear = nn.Linear(in_channels, out_channels, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_channels, dtype=torch.float32))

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
        self_idx = torch.arange(num_nodes, device=x.device, dtype=edge_src.dtype)
        all_src = torch.cat([edge_src, self_idx], dim=0)
        all_dst = torch.cat([edge_dst, self_idx], dim=0)

        ones = x.new_ones((all_dst.shape[0],))
        deg = x.new_zeros((num_nodes,))
        deg.index_add_(0, all_dst, ones)
        deg_inv_sqrt = deg.clamp_min(1.0).rsqrt()

        norm = deg_inv_sqrt[all_src] * deg_inv_sqrt[all_dst]
        h = self.linear(x)
        msg = h[all_src] * norm.unsqueeze(-1)

        out = h.new_zeros((num_nodes, self.out_channels))
        out.index_add_(0, all_dst, msg)
        out = out + self.bias
        return out.contiguous()
