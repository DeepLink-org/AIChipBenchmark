# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TriangleNonConformingPolynomialShapeFunctions

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/fem/space/shape/triangle_shape_function.py#L481
Evaluates the exact polynomial expansion of the source finite-element basis, with source DOF ordering. Constant coefficients are extracted offline from the original reference basis in double precision.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'points-64': {'count': 64, 'degree': 1}, 'points-1024': {'count': 1024, 'degree': 2}}
DEFAULT_PROFILE = 'points-64'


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
    coords = torch.rand(profile["count"], 3, generator=generator)
    coords = coords / coords.sum(dim=-1, keepdim=True)
    return [coords]


_POLYNOMIALS = {1: (3, ((0, 0, 1), (0, 1, 0), (1, 0, 0)),
     [[-0.3333333333333, -0.3333333333333, 1.666666666667],
      [-0.3333333333333, 1.666666666667, -0.3333333333333],
      [1.666666666667, -0.3333333333333, -0.3333333333333]]),
 2: (6, ((0, 0, 1), (0, 0, 2), (0, 1, 0), (0, 1, 1), (0, 2, 0), (1, 0, 0), (1, 0, 1), (1, 1, 0), (2, 0, 0)),
     [[0.1652091358881, 0.1652091358881, -1.330418271776, 0.0, 0.0, 0.0],
      [0.0545881171618, 0.0545881171618, 3.540025555752, 0.1091762343236, -0.8791890121997, -0.8791890121997],
      [0.1652091358881, -1.330418271776, 0.1652091358881, 0.0, 0.0, 0.0],
      [0.1091762343236, -0.8791890121997, -0.8791890121997, -0.7700127778761, 7.189227345828,
       -0.7700127778761],
      [0.0545881171618, 3.540025555752, 0.0545881171618, -0.8791890121997, -0.8791890121997, 0.1091762343236],
      [-1.330418271776, 0.1652091358881, 0.1652091358881, 0.0, 0.0, 0.0],
      [-0.8791890121997, 0.1091762343236, -0.8791890121997, -0.7700127778761, -0.7700127778761,
       7.189227345828],
      [-0.8791890121997, -0.8791890121997, 0.1091762343236, 7.189227345828, -0.7700127778761,
       -0.7700127778761],
      [3.540025555752, 0.0545881171618, 0.0545881171618, -0.8791890121997, 0.1091762343236,
       -0.8791890121997]])}


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        self.nodes, powers, coefficients = _POLYNOMIALS[self.profile['degree']]
        self.register_buffer('powers', torch.tensor(powers, dtype=torch.long))
        self.register_buffer('coefficients', torch.tensor(coefficients, dtype=torch.float64))

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        coordinates, = inputs
        points = coordinates[:, :3]
        monomials = points.unsqueeze(1).pow(self.powers).prod(dim=-1)
        weights = monomials @ self.coefficients.to(dtype=points.dtype)
        return weights
