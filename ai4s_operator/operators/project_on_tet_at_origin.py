"""
project_on_tet_at_origin operator (Warp fem).

Computes the exact Euclidean closest-point projection of batched 3D query points
onto the reference unit simplex tetrahedron:
    Delta_3 = { (x, y, z) : x >= 0, y >= 0, z >= 0, x + y + z <= 1 }
using branch-free KKT / 3D probability-simplex projection, returning both the
projected barycentric coordinates and squared projection distances.
"""

from __future__ import annotations

import torch
import torch.nn as nn

PROFILES = {
    "queries_medium": {
        "num_points": 65536,
    },
    "queries_large": {
        "num_points": 262144,
    },
}

DEFAULT_PROFILE = "queries_medium"


def get_profile(profile_name: str | None = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {list(PROFILES)}")
    return dict(PROFILES[name])


def get_init_inputs(profile_name: str | None = None) -> list:
    return []


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)
    # Sample points spanning interior, faces, edges, and exterior of the unit tetrahedron
    points = torch.randn(cfg["num_points"], 3, generator=gen, dtype=torch.float32) * 0.9 + 0.3
    return [points]


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Case 1: Orthant projection q = max(p, 0); exact whenever sum(q) <= 1
        q = points.clamp_min(0.0)
        q_sum = q.sum(dim=-1, keepdim=True)
        in_unit_halfspace = q_sum <= 1.0

        # Case 2: Active hyperplane x + y + z = 1 -> exact projection onto 2-simplex
        s, _ = torch.sort(points, dim=-1, descending=True)
        s0 = s[:, 0:1]
        s1 = s[:, 1:2]
        s2 = s[:, 2:3]

        tau1 = s0 - 1.0
        tau2 = 0.5 * (s0 + s1 - 1.0)
        tau3 = (s0 + s1 + s2 - 1.0) / 3.0

        tau = torch.where(s2 > tau3, tau3, torch.where(s1 > tau2, tau2, tau1))
        simplex_proj = (points - tau).clamp_min(0.0)

        projected = torch.where(in_unit_halfspace, q, simplex_proj)
        diff = points - projected
        dist_sq = (diff * diff).sum(dim=-1)
        return projected.contiguous(), dist_sq.contiguous()
