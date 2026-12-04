# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SquareNonConformingPolynomialShapeFunctions

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/fem/space/shape/square_shape_function.py#L742
Evaluates the exact polynomial expansion of the source finite-element basis, with source DOF ordering. Constant coefficients are extracted offline from the original reference basis in double precision.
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


_POLYNOMIALS = {1: (3, ((0, 0), (0, 1), (1, 0)),
     [[1.244016935856, 0.08931639747704, -0.3333333333333],
      [-0.6666666666667, -0.6666666666667, 1.333333333333], [-1.154700538379, 1.154700538379, 0.0]]),
 2: (6, ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0)),
     [[1.851139337538, -0.07336155976049, 0.5555555555556, 0.4444444444444, -0.1190885299694,
       -1.658689247808],
      [-2.65071182895, 0.4284896067279, -3.111111111111, -3.555555555556, 1.365243008766, 7.523645880122],
      [0.8888888888889, 0.8888888888889, 3.555555555556, 1.777777777778, -3.555555555556, -3.555555555556],
      [-4.591167563965, -0.7421657693679, 0.0, 5.333333333333, -1.539600717839, 1.539600717839],
      [3.079201435678, -3.079201435678, 0.0, 0.0, 6.158402871356, -6.158402871356],
      [2.666666666667, 2.666666666667, 0.0, -5.333333333333, 0.0, 0.0]])}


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
