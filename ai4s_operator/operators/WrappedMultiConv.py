"""
WrappedMultiConv operator (MindScience PowerFlowNet).

Parallel multi-order Chebyshev spectral graph convolution branches over a power
grid graph: computes scaled normalized Laplacian Chebyshev polynomials T_k(L_hat) X
across short-range and long-range spectral branches and fuses them via a residual
projection.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

PROFILES = {
    "grid_medium": {
        "num_nodes": 1024,
        "num_edges": 8192,
        "in_channels": 64,
        "out_channels": 64,
        "k_local": 2,
        "k_global": 4,
    },
    "grid_large": {
        "num_nodes": 2048,
        "num_edges": 16384,
        "in_channels": 128,
        "out_channels": 128,
        "k_local": 3,
        "k_global": 5,
    },
}

DEFAULT_PROFILE = "grid_medium"


def get_profile(profile_name: str | None = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {list(PROFILES)}")
    return dict(PROFILES[name])


def get_init_inputs(profile_name: str | None = None) -> list:
    cfg = get_profile(profile_name)
    return [cfg["in_channels"], cfg["out_channels"], cfg["k_local"], cfg["k_global"]]


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)

    x = torch.randn(cfg["num_nodes"], cfg["in_channels"], generator=gen, dtype=torch.float32)
    edge_src = torch.randint(0, cfg["num_nodes"], (cfg["num_edges"],), generator=gen, dtype=torch.int64)
    edge_dst = torch.randint(0, cfg["num_nodes"], (cfg["num_edges"],), generator=gen, dtype=torch.int64)
    edge_weight = torch.rand(cfg["num_edges"], generator=gen, dtype=torch.float32) + 0.2
    return [x, edge_src, edge_dst, edge_weight]


class Model(nn.Module):
    def __init__(
        self,
        in_channels: int = 64,
        out_channels: int = 64,
        k_local: int = 2,
        k_global: int = 4,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.k_local = int(k_local)
        self.k_global = int(k_global)

        self.local_weights = nn.ModuleList(
            [nn.Linear(in_channels, out_channels, bias=False) for _ in range(self.k_local)]
        )
        self.global_weights = nn.ModuleList(
            [nn.Linear(in_channels, out_channels, bias=False) for _ in range(self.k_global)]
        )
        self.fuse = nn.Linear(2 * out_channels, out_channels)
        self.norm = nn.LayerNorm(out_channels)
        self.skip = nn.Linear(in_channels, out_channels)

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def _apply_scaled_laplacian(
        self,
        h: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        norm_w: torch.Tensor,
    ) -> torch.Tensor:
        # L_hat = (2 / lambda_max) L_sym - I ~= -D^{-1/2} A D^{-1/2} (for lambda_max = 2)
        msg = h[edge_src] * norm_w.unsqueeze(-1)
        out = h.new_zeros(h.shape)
        out.index_add_(0, edge_dst, msg)
        return -out

    def forward(
        self,
        x: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> torch.Tensor:
        num_nodes = x.shape[0]
        w = edge_weight.clamp_min(1e-6)
        deg = x.new_zeros((num_nodes,))
        deg.index_add_(0, edge_dst, w)
        deg_inv_sqrt = deg.clamp_min(1e-6).rsqrt()
        norm_w = w * deg_inv_sqrt[edge_src] * deg_inv_sqrt[edge_dst]

        max_k = max(self.k_local, self.k_global)
        cheb_basis: list[torch.Tensor] = [x]
        if max_k > 1:
            t1 = self._apply_scaled_laplacian(x, edge_src, edge_dst, norm_w)
            cheb_basis.append(t1)
        for _ in range(2, max_k):
            t_next = (
                2.0 * self._apply_scaled_laplacian(cheb_basis[-1], edge_src, edge_dst, norm_w)
                - cheb_basis[-2]
            )
            cheb_basis.append(t_next)

        local_out = self.local_weights[0](cheb_basis[0])
        for k in range(1, self.k_local):
            local_out = local_out + self.local_weights[k](cheb_basis[k])

        global_out = self.global_weights[0](cheb_basis[0])
        for k in range(1, self.k_global):
            global_out = global_out + self.global_weights[k](cheb_basis[k])

        fused = self.fuse(F.silu(torch.cat([local_out, global_out], dim=-1)))
        out = self.norm(fused + self.skip(x))
        return out.contiguous()
