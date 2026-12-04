# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""project_linear_system

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/fem/dirichlet.py#L149
Warp's strong Dirichlet projection for a diagonal orthogonal projector, with matrix and right-hand-side updates.
"""

import torch
from torch import nn


PROFILES = {'system-32': {'size': 32}, 'system-128': {'size': 128}}
DEFAULT_PROFILE = 'system-32'


def get_profile(profile_name=None):
    profile_name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[profile_name])
    except KeyError as exc:
        raise ValueError(f"unknown profile {profile_name!r}; choose from {tuple(PROFILES)}") from exc


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    n = profile["size"]
    r = torch.randn(n, n, generator=generator)
    matrix = r.T @ r + torch.eye(n)
    rhs = torch.randn(n, generator=generator)
    constrained = (torch.arange(n) % 7 == 0).to(matrix.dtype)
    fixed = torch.randn(n, generator=generator) * constrained
    return [matrix, rhs, constrained, fixed]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        matrix, rhs, constrained, fixed = inputs
        free = 1 - constrained
        projected = matrix * free[:, None] * free[None, :] + torch.diag(constrained)
        shifted = (rhs - matrix @ fixed) * free + fixed
        return projected, shifted
