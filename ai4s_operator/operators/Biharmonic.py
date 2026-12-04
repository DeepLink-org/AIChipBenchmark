# Copyright (c) 2023 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Biharmonic

Source: https://github.com/PaddlePaddle/PaddleScience/blob/c0c71321b334dc2c7aa37e56821b7aaf0a1889dd/ppsci/equation/pde/biharmonic.py#L26
Original PaddleScience PDE residual, evaluated using explicit Torch derivatives of a synthetic spatial field.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'points-256': {'n': 256, 'dim': 2}, 'points-4096': {'n': 4096, 'dim': 3}}
DEFAULT_PROFILE = 'points-256'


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
    return [torch.rand(profile["n"], profile["dim"], generator=generator)]


def laplace(values, points):
    first = torch.autograd.grad(values.sum(), points, create_graph=True)[0]
    diagonals = [torch.autograd.grad(first[:, i].sum(), points, create_graph=True)[0][:, i:i+1]
                 for i in range(points.shape[1])]
    return torch.stack(diagonals).sum(dim=0)


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        points, = inputs
        with torch.enable_grad():
            points = points.requires_grad_(True)
            field = (points * 2).sin().prod(dim=-1, keepdim=True)
            return laplace(laplace(field, points), points) - 0.25
