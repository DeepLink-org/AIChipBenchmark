# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MeshQueryAABB

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/types.py
Catalog ref: ai4s_ops.xlsx · AI4S 算子第 485 行 (Warp, L2)
Triangle-mesh per-face AABB construction and batched query-AABB overlap test & intersection volume aggregation.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {
    "mesh-64": {"queries": 64, "faces": 128},
    "mesh-256": {"queries": 256, "faces": 512},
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
    v0 = torch.randn(f, 3, generator=generator)
    tri = torch.stack(
        (v0, v0 + torch.randn(f, 3, generator=generator) * 0.35, v0 + torch.randn(f, 3, generator=generator) * 0.35),
        dim=1,
    )
    q_center = torch.randn(q, 3, generator=generator)
    q_half = torch.rand(q, 3, generator=generator) * 0.4 + 0.15
    return [q_center - q_half, q_center + q_half, tri]


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        q_low, q_high, tri = inputs
        f_low = tri.amin(dim=1)
        f_high = tri.amax(dim=1)
        overlap_low = torch.maximum(q_low[:, None, :], f_low[None, :, :])
        overlap_high = torch.minimum(q_high[:, None, :], f_high[None, :, :])
        extent = (overlap_high - overlap_low).clamp_min(0.0)
        volumes = extent.prod(dim=-1)
        hit_mask = (overlap_low <= overlap_high).all(dim=-1).to(q_low.dtype)
        return volumes.sum(dim=-1), hit_mask.sum(dim=-1)
