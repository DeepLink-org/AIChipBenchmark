# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""transform_twist

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/math.py
Catalog ref: ai4s_ops.xlsx · AI4S 算子第 518 行 (Warp, L2)
Featherstone 6D spatial velocity twist transformation by rigid transform (p, q): w' = Rw, v' = Rv + p x (Rw).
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
    pos = torch.randn(n, 3, generator=generator)
    quat = torch.randn(n, 4, generator=generator)
    quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    twist = torch.randn(n, 6, generator=generator)  # (angular[3], linear[3])
    return [pos, quat, twist]


def _quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q_xyz = q[..., :3]
    q_w = q[..., 3:4]
    t = 2.0 * torch.linalg.cross(q_xyz, v, dim=-1)
    return v + q_w * t + torch.linalg.cross(q_xyz, t, dim=-1)


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        pos, quat, twist = inputs
        q = quat / torch.sqrt((quat * quat).sum(dim=-1, keepdim=True) + 1e-12)
        w = twist[..., :3]
        v = twist[..., 3:]
        w_out = _quat_rotate(q, w)
        v_out = _quat_rotate(q, v) + torch.linalg.cross(pos, w_out, dim=-1)
        return torch.cat((w_out, v_out), dim=-1)
