# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PicQuadrature

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/fem/quadrature/pic_quadrature.py
Locates particles in a structured mesh and accumulates their physical measures per cell before integrating the per-particle field.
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
        origins = grid_origins(side, offset)
        positions = origins + (0.5 / side)
        measure = torch.full_like(positions[:, 0], 1 / (side * side))
        cell_xy = (positions * side).floor().long().clamp(0, side - 1)
        cell_index = cell_xy[:, 0] * side + cell_xy[:, 1]
        result = measure.new_zeros(side * side).index_add(0, cell_index, field(positions, offset) * measure)
        return result.sum(dtype=torch.float64)
