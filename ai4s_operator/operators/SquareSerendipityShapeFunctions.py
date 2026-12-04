# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SquareSerendipityShapeFunctions

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/fem/space/shape/square_shape_function.py#L471
Evaluates the exact polynomial expansion of the source finite-element basis, with source DOF ordering. Constant coefficients are extracted offline from the original reference basis in double precision.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'points-64': {'count': 64, 'degree': 2}, 'points-1024': {'count': 1024, 'degree': 3}}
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
    coords[:, 2] = 0
    return [coords]


_POLYNOMIALS = {2: (8, ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1)),
     [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [-3.0, -1.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0],
      [2.0, 2.0, 0.0, 0.0, 0.0, -4.0, 0.0, 0.0], [-3.0, 0.0, -1.0, 0.0, 4.0, 0.0, 0.0, 0.0],
      [5.0, -1.0, -1.0, -3.0, -4.0, -4.0, 4.0, 4.0], [-2.0, -2.0, 2.0, 2.0, 0.0, 4.0, 0.0, -4.0],
      [2.0, 0.0, 2.0, 0.0, -4.0, 0.0, 0.0, 0.0], [-2.0, 2.0, -2.0, 2.0, 4.0, 0.0, -4.0, 0.0]]),
 3: (12, ((0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1), (3, 0), (3, 1)),
     [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      [-6.0, 1.0, 0.0, 0.0, 0.0, 8.09016994375, 0.0, 0.0, 0.0, -3.09016994375, 0.0, 0.0],
      [10.0, -5.0, 0.0, 0.0, 0.0, -19.27050983125, 0.0, 0.0, 0.0, 14.27050983125, 0.0, 0.0],
      [-5.0, 5.0, 0.0, 0.0, 0.0, 11.1803398875, 0.0, 0.0, 0.0, -11.1803398875, 0.0, 0.0],
      [-6.0, 0.0, 1.0, 0.0, 8.090169943749, 0.0, 0.0, 0.0, -3.090169943749, 0.0, 0.0, 0.0],
      [11.0, -6.0, -6.0, 1.0, -8.09016994375, -8.09016994375, 8.09016994375, 8.09016994375, 3.090169943749,
       3.09016994375, -3.09016994375, -3.09016994375],
      [-10.0, 5.0, 10.0, -5.0, 0.0, 19.27050983125, 0.0, -19.27050983125, 0.0, -14.27050983125, 0.0,
       14.27050983125],
      [5.0, -5.0, -5.0, 5.0, 0.0, -11.1803398875, 0.0, 11.1803398875, 0.0, 11.1803398875, 0.0,
       -11.1803398875],
      [10.0, 0.0, -5.0, 0.0, -19.27050983125, 0.0, 0.0, 0.0, 14.27050983125, 0.0, 0.0, 0.0],
      [-10.0, 10.0, 5.0, -5.0, 19.27050983125, 0.0, -19.27050983125, 0.0, -14.27050983125, 0.0,
       14.27050983125, 0.0],
      [-5.0, 0.0, 5.0, 0.0, 11.1803398875, 0.0, 0.0, 0.0, -11.1803398875, 0.0, 0.0, 0.0],
      [5.0, -5.0, -5.0, 5.0, -11.1803398875, 0.0, 11.1803398875, 0.0, 11.1803398875, 0.0, -11.1803398875,
       0.0]])}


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
        points = coordinates[:, :2]
        monomials = points.unsqueeze(1).pow(self.powers).prod(dim=-1)
        weights = monomials @ self.coefficients.to(dtype=points.dtype)
        return weights
