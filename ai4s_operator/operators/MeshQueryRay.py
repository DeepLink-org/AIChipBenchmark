# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MeshQueryRay

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/types.py
Catalog ref: ai4s_ops.xlsx · AI4S 算子第 488 行 (Warp, L2)
Batched Moller-Trumbore ray-triangle-mesh intersection kernel returning nearest hit distance and barycentric coordinates.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {
    "rays-64": {"rays": 64, "faces": 64, "max_t": 20.0},
    "rays-256": {"rays": 256, "faces": 256, "max_t": 20.0},
}
DEFAULT_PROFILE = "rays-64"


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
    r = profile["rays"]
    f = profile["faces"]
    # Triangles placed roughly around z = 2.0, rays cast from z = 0 toward +z
    v0 = torch.randn(f, 3, generator=generator) * torch.tensor([1.0, 1.0, 0.3]) + torch.tensor([0.0, 0.0, 2.5])
    e1 = torch.randn(f, 3, generator=generator) * 0.4 + torch.tensor([0.45, 0.0, 0.0])
    e2 = torch.randn(f, 3, generator=generator) * 0.4 + torch.tensor([0.0, 0.45, 0.0])
    tri = torch.stack((v0, v0 + e1, v0 + e2), dim=1)

    origins = torch.randn(r, 3, generator=generator) * torch.tensor([0.6, 0.6, 0.1])
    dirs = torch.randn(r, 3, generator=generator) * torch.tensor([0.35, 0.35, 0.1]) + torch.tensor([0.0, 0.0, 1.0])
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    return [origins, dirs, tri]


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        origins, dirs, tri = inputs
        max_t = float(self.profile["max_t"])
        eps = 1e-6

        v0 = tri[None, :, 0, :]
        e1 = tri[None, :, 1, :] - v0
        e2 = tri[None, :, 2, :] - v0
        d = dirs[:, None, :]
        o = origins[:, None, :]

        pvec = torch.linalg.cross(d.expand(-1, e2.shape[1], -1), e2.expand(d.shape[0], -1, -1), dim=-1)
        det = (e1 * pvec).sum(dim=-1)
        safe_det = torch.where(det.abs() > eps, det, torch.ones_like(det))
        inv_det = 1.0 / safe_det

        tvec = o - v0
        u = (tvec * pvec).sum(dim=-1) * inv_det
        qvec = torch.linalg.cross(tvec, e1.expand_as(tvec), dim=-1)
        v = (d * qvec).sum(dim=-1) * inv_det
        t = (e2 * qvec).sum(dim=-1) * inv_det

        hit = (det.abs() > eps) & (u >= 0.0) & (v >= 0.0) & ((u + v) <= 1.0) & (t > eps) & (t < max_t)
        sentinel = torch.full_like(t, max_t)
        valid_t = torch.where(hit, t, sentinel)
        min_t, best_face = valid_t.min(dim=-1)
        best_u = u.gather(1, best_face[:, None]).squeeze(1)
        best_v = v.gather(1, best_face[:, None]).squeeze(1)
        any_hit = hit.any(dim=-1).to(origins.dtype)
        return min_t.contiguous(), (best_u * any_hit).contiguous(), (best_v * any_hit).contiguous()
