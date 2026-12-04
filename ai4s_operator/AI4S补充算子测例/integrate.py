# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""integrate

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/fem/integrate.py#L2725
Applies the scalar weak-form integrand at regular quadrature points and reduces point contributions with cell Jacobian determinants.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'grid-8': {'side': 8}, 'grid-32': {'side': 32}}
DEFAULT_PROFILE = 'grid-8'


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
    return [torch.tensor(0.25)]


def field(position, offset):
    x, y = position.unbind(dim=-1)
    return (x + offset).sin() * y.cos()


def grid_origins(side, like):
    axis = torch.arange(side, device=like.device, dtype=like.dtype)
    return torch.cartesian_prod(axis, axis) / side


def evaluate_quadrature(origins, local_points, weights, offset, side):
    positions = origins[:, None, :] + local_points / side
    # Unit-square Jacobian determinant is the physical cell measure.
    return (field(positions, offset) * weights).sum(dtype=torch.float64) / (side * side)


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        self.side = self.profile["side"]

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        offset, = inputs
        side = self.side
        q = 3 ** -0.5 / 2
        axis = offset.new_tensor([0.5 - q, 0.5 + q])
        points = torch.cartesian_prod(axis, axis)
        weights = torch.full_like(points[:, 0], 0.25)
        return evaluate_quadrature(grid_origins(side, offset), points, weights, offset, side)
