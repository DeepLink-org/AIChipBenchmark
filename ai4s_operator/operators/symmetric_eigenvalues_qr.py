# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""symmetric_eigenvalues_qr

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/fem/linalg.py#L402
Tridiagonalizes each real symmetric 3x3 stress tensor, then applies shifted symmetric QR deflation to obtain principal stresses.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'stress-64': {'count': 64}, 'stress-1024': {'count': 1024}}
DEFAULT_PROFILE = 'stress-64'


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
    sample = torch.randn(profile["count"], 3, 3, generator=generator)
    return [(0.5 * (sample + sample.mT)).contiguous()]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        stress, = inputs
        work_dtype = torch.float64 if stress.dtype == torch.float32 and stress.device.type == 'cpu' else stress.dtype
        matrix = stress.to(work_dtype)
        identity = torch.eye(3, dtype=matrix.dtype, device=matrix.device).expand_as(matrix)
        a, b = matrix[:, 0, 1], matrix[:, 0, 2]
        radius = torch.hypot(a, b)
        safe = radius.clamp_min(torch.finfo(matrix.dtype).tiny)
        c, s = torch.where(radius > 0, a / safe, 1), b / safe
        rotation = identity.clone()
        rotation[:, 1, 1] = rotation[:, 2, 2] = c
        rotation[:, 2, 1] = s
        rotation[:, 1, 2] = -s
        matrix = rotation.mT @ matrix @ rotation
        values = []
        eps = 8 * torch.finfo(matrix.dtype).eps
        for width in (3, 2):
            unit = identity[:, :width, :width]
            for _ in range(40):
                a = matrix[:, -2, -2]
                b = matrix[:, -1, -2]
                d = matrix[:, -1, -1]
                done = b.abs() <= eps * (a.abs() + d.abs() + 1)
                if done.all():
                    break
                delta = (a - d) / 2
                denominator = delta.abs() + torch.hypot(delta, b)
                shift = d - torch.copysign(b.square() / denominator.clamp_min(torch.finfo(matrix.dtype).tiny), delta)
                q, r = torch.linalg.qr(matrix - shift[:, None, None] * unit)
                update = r @ q + shift[:, None, None] * unit
                matrix = torch.where(done[:, None, None], matrix, (update + update.mT) / 2)
            values.append(matrix[:, -1, -1])
            matrix = matrix[:, :-1, :-1]
        values.append(matrix[:, 0, 0])
        return torch.stack(values, dim=-1).sort(dim=-1).values.to(stress.dtype)
