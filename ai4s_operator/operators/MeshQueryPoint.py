# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MeshQueryPoint

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/types.py
Catalog ref: ai4s_ops.xlsx · AI4S 算子第 487 行 (Warp, L2)
Exact 3D point-to-triangle-mesh closest-point projection (Voronoi regions) and signed distance query in pure PyTorch.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {
    "mesh-64": {"queries": 64, "faces": 64},
    "mesh-256": {"queries": 256, "faces": 256},
}
DEFAULT_PROFILE = "mesh-64"


def get_profile(profile_name=None):
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[name])
    except KeyError:
        raise ValueError(f"unknown profile {name!r}; choose from {tuple(PROFILES)}") from None


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    q = profile["queries"]
    f = profile["faces"]
    # Build well-conditioned non-degenerate triangles
    v0 = torch.randn(f, 3, generator=generator)
    e1 = torch.randn(f, 3, generator=generator) * 0.4 + torch.tensor([0.3, 0.0, 0.0])
    e2 = torch.randn(f, 3, generator=generator) * 0.4 + torch.tensor([0.0, 0.3, 0.0])
    tri = torch.stack((v0, v0 + e1, v0 + e2), dim=1)  # (F, 3, 3)
    points = torch.randn(q, 3, generator=generator) * 1.5
    return [points, tri]


def _closest_point_on_triangles(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor):
    """Ericson's exact Voronoi-region closest point from points p (Q,1,3) to triangles (1,F,3)."""
    ab = b - a
    ac = c - a
    ap = p - a

    d1 = (ab * ap).sum(dim=-1)
    d2 = (ac * ap).sum(dim=-1)
    bp = p - b
    d3 = (ab * bp).sum(dim=-1)
    d4 = (ac * bp).sum(dim=-1)
    cp = p - c
    d5 = (ab * cp).sum(dim=-1)
    d6 = (ac * cp).sum(dim=-1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default interior barycentric coordinates
    denom_in = (va + vb + vc).clamp_min(1e-12)
    v_in = vb / denom_in
    w_in = vc / denom_in
    closest = a + ab * v_in[..., None] + ac * w_in[..., None]

    # Edge BC
    edge_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    w_bc = ((d4 - d3) / ((d4 - d3) + (d5 - d6)).clamp_min(1e-12)).clamp(0.0, 1.0)
    closest = torch.where(edge_bc[..., None], b + (c - b) * w_bc[..., None], closest)

    # Edge AC
    edge_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    w_ac = (d2 / (d2 - d6).clamp_min(1e-12)).clamp(0.0, 1.0)
    closest = torch.where(edge_ac[..., None], a + ac * w_ac[..., None], closest)

    # Edge AB
    edge_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    v_ab = (d1 / (d1 - d3).clamp_min(1e-12)).clamp(0.0, 1.0)
    closest = torch.where(edge_ab[..., None], a + ab * v_ab[..., None], closest)

    # Vertex regions A, B, C
    vert_c = (d6 >= 0) & (d5 <= d6)
    closest = torch.where(vert_c[..., None], c.expand_as(closest), closest)
    vert_b = (d3 >= 0) & (d4 <= d3)
    closest = torch.where(vert_b[..., None], b.expand_as(closest), closest)
    vert_a = (d1 <= 0) & (d2 <= 0)
    closest = torch.where(vert_a[..., None], a.expand_as(closest), closest)
    return closest


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        points, tri = inputs
        a = tri[None, :, 0, :]
        b = tri[None, :, 1, :]
        c = tri[None, :, 2, :]
        p = points[:, None, :]

        closest = _closest_point_on_triangles(p, a, b, c)  # (Q, F, 3)
        diff = p - closest
        dist_sq = (diff * diff).sum(dim=-1)
        min_dist_sq, best_idx = dist_sq.min(dim=-1)

        gather_idx = best_idx[:, None, None].expand(-1, 1, 3)
        best_pt = closest.gather(1, gather_idx).squeeze(1)
        normals = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
        best_n = normals[best_idx]
        sign = torch.where(((points - best_pt) * best_n).sum(dim=-1) >= 0, 1.0, -1.0).to(points.dtype)
        signed_dist = sign * torch.sqrt(min_dist_sq + 1e-12)
        return signed_dist, best_pt
