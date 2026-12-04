# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TrianglePolynomialShapeFunctions

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/fem/space/shape/triangle_shape_function.py#L72
Warp simplex node weights on the linear and quadratic paths. Vertex and edge basis functions are ordered as in the reference element.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'linear-128': {'n': 128, 'order': 1}, 'quadratic-2048': {'n': 2048, 'order': 2}}
DEFAULT_PROFILE = 'linear-128'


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
    x = torch.rand(profile["n"], 3, generator=generator)
    return [x / x.sum(-1, keepdim=True)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pairs = [(0, 1), (1, 2), (2, 0)]
        if 3 == 4:
            pairs.extend([(0, 3), (1, 3), (2, 3)])
        self.register_buffer("edges", torch.tensor(pairs, dtype=torch.long))

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, = inputs
        if self.profile["order"] == 1:
            return x
        vertex = x * (2*x - 1)
        edge = 4 * x[:, self.edges[:, 0]] * x[:, self.edges[:, 1]]
        return torch.cat((vertex, edge), dim=-1)
