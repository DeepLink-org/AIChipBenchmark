# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""inverse_qr

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/fem/linalg.py#L309
Warp's 3-D finite element or rigid-body tensor algebra, expressed using batched Torch operations.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'cells-128': {'cells': 128}, 'cells-4096': {'cells': 4096}}
DEFAULT_PROFILE = 'cells-128'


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
    x = torch.randn(profile["cells"], 3, 3, generator=generator)
    return [x.transpose(-1, -2) @ x + 0.5 * torch.eye(3)]


def solve_upper(matrix, rhs):
    solution = []
    for i in range(rhs.shape[-1] - 1, -1, -1):
        dot = sum(matrix[..., i, j] * x for j, x in zip(range(rhs.shape[-1] - 1, i, -1), solution))
        diagonal = matrix[..., i, i]
        safe = torch.where(diagonal == 0, torch.ones_like(diagonal), diagonal)
        solution.append(torch.where(diagonal == 0, 0, (rhs[..., i] - dot) / safe))
    return torch.stack(list(reversed(solution)), dim=-1)


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, = inputs
        q, r = torch.linalg.qr(x)
        return torch.stack([solve_upper(r, column) for column in q.unbind(-2)], dim=-1)
