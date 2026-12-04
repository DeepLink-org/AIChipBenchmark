# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CubeNonConformingPolynomialShapeFunctions

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/fem/space/shape/cube_shape_function.py#L905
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

    return [coords]


_POLYNOMIALS = {1: (4, ((0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0)),
     [[1.465925826289, 0.2411809548975, -0.2071067811865, -0.5], [-0.5, -0.5, -0.5, 1.5],
      [-0.7071067811865, -0.7071067811865, 1.414213562373, 0.0],
      [-1.224744871392, 1.224744871392, 0.0, 0.0]]),
 2: (10,
     ((0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 1, 0), (0, 1, 1), (0, 2, 0), (1, 0, 0), (1, 0, 1), (1, 1, 0),
      (2, 0, 0)),
     [[2.831951230074, -0.124844448887, 0.2928932188135, 1.0, 1.414213562373, -0.1998008450093,
       -1.214412717364, -2.931851652578, -0.482361909795, 0.4142135623731],
      [-2.431851652578, 0.01763809020504, 0.9142135623731, -4.5, -3.414213562373, -0.06814834742186,
       -2.517638090205, 9.795554957734, 2.447085729385, -0.2426406871193],
      [0.5, 0.5, 0.5, 4.5, 1.0, 1.0, 1.0, -3.0, -3.0, -3.0],
      [-3.439157588755, 0.02494402638233, -2.585786437627, 0.0, -4.828427124746, 1.950111947235,
       8.878315177511, 1.414213562373, 1.414213562373, -2.828427124746],
      [1.414213562373, 1.414213562373, -2.828427124746, 0.0, 2.828427124746, -1.414213562373, -1.414213562373,
       -4.242640687119, -4.242640687119, 8.485281374239],
      [1.0, 1.0, 4.0, 0.0, 2.0, -4.0, -4.0, 0.0, 0.0, 0.0],
      [-5.95679567896, -0.04320432103953, 0.0, 0.0, 6.0, -1.014611872355, 1.014611872355, 2.449489742783,
       -2.449489742783, 0.0],
      [2.449489742783, -2.449489742783, 0.0, 0.0, 0.0, -2.449489742783, 2.449489742783, -7.34846922835,
       7.34846922835, 0.0],
      [3.464101615138, -3.464101615138, 0.0, 0.0, 0.0, 6.928203230276, -6.928203230276, 0.0, 0.0, 0.0],
      [3.0, 3.0, 0.0, 0.0, -6.0, 0.0, 0.0, 0.0, 0.0, 0.0]])}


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
