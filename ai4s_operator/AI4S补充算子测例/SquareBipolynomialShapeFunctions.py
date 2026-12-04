# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SquareBipolynomialShapeFunctions

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/fem/space/shape/square_shape_function.py#L44
Tensor product of Warp's one-dimensional Lagrange weights at closed Lobatto nodes. Output order matches the reference cell node indices.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'linear-128': {'n': 128, 'order': 1}, 'cubic-2048': {'n': 2048, 'order': 3}}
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
    return [torch.rand(profile["n"], 2, generator=generator)]


def lagrange_weights(x, nodes):
    delta = x[..., None, None] - nodes
    normalizer = nodes[:, None] - nodes
    diagonal = torch.eye(nodes.numel(), dtype=torch.bool, device=nodes.device)
    denominator = normalizer.masked_fill(diagonal, 1)
    return ((delta / denominator).masked_fill(diagonal, 1)).prod(dim=-1)


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        order = self.profile["order"]
        a = (1 - 5**-0.5) / 2
        nodes = torch.tensor([0., 1.] if order == 1 else [0., a, 1-a, 1.], dtype=torch.float64)
        self.register_buffer("nodes", nodes)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, = inputs
        weights = lagrange_weights(x, self.nodes.to(x)).unbind(dim=1)
        out = weights[0]
        for axis in weights[1:]:
            out = (out[:, :, None] * axis[:, None, :]).flatten(1)
        return out
