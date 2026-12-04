# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CubeBSplineShapeFunctions

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/fem/space/shape/cube_shape_function.py#L1379
Evaluates the source tensor-product finite-element basis at physical reference-element coordinates, using the original one-dimensional B-spline pieces and DOF order.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'small': {'points': 64, 'degree': 1}, 'expanded': {'points': 1024, 'degree': 2}}
DEFAULT_PROFILE = 'small'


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
    coordinates = torch.rand(profile["points"], 3, generator=generator)
    return [coordinates]


_NODES = {1: ((0.0, 0.0, 0.0),
     (0.0, 0.0, 1.0),
     (0.0, 1.0, 0.0),
     (0.0, 1.0, 1.0),
     (1.0, 0.0, 0.0),
     (1.0, 0.0, 1.0),
     (1.0, 1.0, 0.0),
     (1.0, 1.0, 1.0)),
 2: ((-1.0, -1.0, -1.0),
     (-1.0, -1.0, 0.0),
     (-1.0, -1.0, 1.0),
     (-1.0, -1.0, 2.0),
     (-1.0, 0.0, -1.0),
     (-1.0, 0.0, 0.0),
     (-1.0, 0.0, 1.0),
     (-1.0, 0.0, 2.0),
     (-1.0, 1.0, -1.0),
     (-1.0, 1.0, 0.0),
     (-1.0, 1.0, 1.0),
     (-1.0, 1.0, 2.0),
     (-1.0, 2.0, -1.0),
     (-1.0, 2.0, 0.0),
     (-1.0, 2.0, 1.0),
     (-1.0, 2.0, 2.0),
     (0.0, -1.0, -1.0),
     (0.0, -1.0, 0.0),
     (0.0, -1.0, 1.0),
     (0.0, -1.0, 2.0),
     (0.0, 0.0, -1.0),
     (0.0, 0.0, 0.0),
     (0.0, 0.0, 1.0),
     (0.0, 0.0, 2.0),
     (0.0, 1.0, -1.0),
     (0.0, 1.0, 0.0),
     (0.0, 1.0, 1.0),
     (0.0, 1.0, 2.0),
     (0.0, 2.0, -1.0),
     (0.0, 2.0, 0.0),
     (0.0, 2.0, 1.0),
     (0.0, 2.0, 2.0),
     (1.0, -1.0, -1.0),
     (1.0, -1.0, 0.0),
     (1.0, -1.0, 1.0),
     (1.0, -1.0, 2.0),
     (1.0, 0.0, -1.0),
     (1.0, 0.0, 0.0),
     (1.0, 0.0, 1.0),
     (1.0, 0.0, 2.0),
     (1.0, 1.0, -1.0),
     (1.0, 1.0, 0.0),
     (1.0, 1.0, 1.0),
     (1.0, 1.0, 2.0),
     (1.0, 2.0, -1.0),
     (1.0, 2.0, 0.0),
     (1.0, 2.0, 1.0),
     (1.0, 2.0, 2.0),
     (2.0, -1.0, -1.0),
     (2.0, -1.0, 0.0),
     (2.0, -1.0, 1.0),
     (2.0, -1.0, 2.0),
     (2.0, 0.0, -1.0),
     (2.0, 0.0, 0.0),
     (2.0, 0.0, 1.0),
     (2.0, 0.0, 2.0),
     (2.0, 1.0, -1.0),
     (2.0, 1.0, 0.0),
     (2.0, 1.0, 1.0),
     (2.0, 1.0, 2.0),
     (2.0, 2.0, -1.0),
     (2.0, 2.0, 0.0),
     (2.0, 2.0, 1.0),
     (2.0, 2.0, 2.0))}


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        self.degree = self.profile['degree']
        self.register_buffer('nodes', torch.tensor(_NODES[self.degree]))

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        coordinates, = inputs
        distance = (coordinates[:, None, :3] - self.nodes).abs()
        if self.degree == 1:
            weights = 1 - distance
        else:
            weights = torch.where(distance < 0.5, 0.75 - distance.square(),
                                  0.5 * (1.5 - distance).clamp_min(0).square())
        return weights.prod(dim=-1)
