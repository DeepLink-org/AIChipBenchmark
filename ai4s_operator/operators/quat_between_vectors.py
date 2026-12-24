# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""quat_between_vectors

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/math.py
Catalog ref: ai4s_ops.xlsx · AI4S 算子第 492 行 (Warp, L2)
Batched shortest-arc unit quaternion q = (x, y, z, w) rotating 3D vector a onto vector b with antiparallel safeguard.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {
    "bodies-256": {"bodies": 256},
    "bodies-4096": {"bodies": 4096},
}
DEFAULT_PROFILE = "bodies-256"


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
    n = profile["bodies"]
    a = torch.randn(n, 3, generator=generator)
    b = torch.randn(n, 3, generator=generator)
    # Normalize to non-zero unit-scale vectors
    a = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    b = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    return [a, b]


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        self.register_buffer("unit_x", torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32))
        self.register_buffer("unit_y", torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32))

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        a, b = inputs
        a_n = a / torch.sqrt((a * a).sum(dim=-1, keepdim=True) + 1e-12)
        b_n = b / torch.sqrt((b * b).sum(dim=-1, keepdim=True) + 1e-12)

        dot = (a_n * b_n).sum(dim=-1, keepdim=True)
        cross = torch.linalg.cross(a_n, b_n, dim=-1)
        w = 1.0 + dot

        # Fallback orthogonal axis for near-antiparallel vectors (dot < -0.9999)
        ortho_ref = torch.where(
            a_n[..., :1].abs() < 0.9,
            self.unit_x.to(dtype=a.dtype),
            self.unit_y.to(dtype=a.dtype),
        )
        ortho_axis = torch.linalg.cross(a_n, ortho_ref, dim=-1)
        ortho_axis = ortho_axis / torch.sqrt((ortho_axis * ortho_axis).sum(dim=-1, keepdim=True) + 1e-12)
        antiparallel = dot < -0.9999

        xyz = torch.where(antiparallel, ortho_axis, cross)
        w_out = torch.where(antiparallel, torch.zeros_like(w), w)
        q = torch.cat((xyz, w_out), dim=-1)
        return q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-12)
