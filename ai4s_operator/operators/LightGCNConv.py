"""
LightGCNConv operator (PGL nn.conv LightGCN).

Multi-layer symmetric degree-normalized neighborhood propagation without linear
feature transformations or nonlinearities:
    E^(k+1) = D^{-1/2} A D^{-1/2} E^(k),   E_out = sum_{k=0}^K alpha_k E^(k).
"""

from __future__ import annotations

import torch
import torch.nn as nn

PROFILES = {
    "graph_medium": {
        "num_nodes": 2048,
        "num_edges": 16384,
        "embed_dim": 128,
        "num_layers": 3,
    },
    "graph_large": {
        "num_nodes": 4096,
        "num_edges": 32768,
        "embed_dim": 192,
        "num_layers": 4,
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
    return [cfg["num_layers"]]


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)

    x = torch.randn(cfg["num_nodes"], cfg["embed_dim"], generator=gen, dtype=torch.float32)
    edge_src = torch.randint(0, cfg["num_nodes"], (cfg["num_edges"],), generator=gen, dtype=torch.int64)
    edge_dst = torch.randint(0, cfg["num_nodes"], (cfg["num_edges"],), generator=gen, dtype=torch.int64)
    return [x, edge_src, edge_dst]


class Model(nn.Module):
    def __init__(self, num_layers: int = 3) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        init_w = torch.full((self.num_layers + 1,), 1.0 / (self.num_layers + 1), dtype=torch.float32)
        self.layer_weights = nn.Parameter(init_w)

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

        norm = (deg_src[edge_src] * deg_dst[edge_dst]).clamp_min(1.0).rsqrt().unsqueeze(-1)

        h = x
        out = self.layer_weights[0] * h
        for layer_idx in range(1, self.num_layers + 1):
            msg = h[edge_src] * norm
            h_next = h.new_zeros(h.shape)
            h_next.index_add_(0, edge_dst, msg)
            h = h_next
            out = out + self.layer_weights[layer_idx] * h
        return out.contiguous()
