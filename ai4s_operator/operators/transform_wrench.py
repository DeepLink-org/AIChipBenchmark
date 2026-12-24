# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""transform_wrench

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/math.py
Catalog ref: ai4s_ops.xlsx · AI4S 算子第 519 行 (Warp, L2)
Featherstone 6D spatial force wrench dual transformation by rigid transform (p, q): tau' = R tau + p x (R f), f' = R f.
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
    wrench = torch.randn(n, 6, generator=generator)  # (torque[3], force[3])
    return [pos, quat, wrench]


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
        pos, quat, wrench = inputs
        q = quat / torch.sqrt((quat * quat).sum(dim=-1, keepdim=True) + 1e-12)
        torque = wrench[..., :3]
        force = wrench[..., 3:]
        f_out = _quat_rotate(q, force)
        tau_out = _quat_rotate(q, torque) + torch.linalg.cross(pos, f_out, dim=-1)
        return torch.cat((tau_out, f_out), dim=-1)
