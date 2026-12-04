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

"""FractionalPoisson

Source: https://github.com/PaddlePaddle/PaddleScience/blob/c0c71321b334dc2c7aa37e56821b7aaf0a1889dd/ppsci/equation/fpde/fractional_poisson.py#L47
Evaluates the disk fractional Poisson residual using the source directional Gauss quadrature and shifted first-order Grunwald stencil.
"""

from __future__ import annotations

import torch
from torch import nn
import math

PROFILES = {'disk-32': {'points': 32, 'steps': 16}, 'disk-96': {'points': 96, 'steps': 28}}
DEFAULT_PROFILE = 'disk-32'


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
    theta = torch.arange(profile["points"], dtype=torch.float64) * (2 * torch.pi / profile["points"])
    return [torch.stack((0.35 * torch.cos(theta), 0.35 * torch.sin(theta)), -1)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        count = self.profile['steps']
        degree = torch.arange(1, count, dtype=torch.float64)
        beta = degree / torch.sqrt(4 * degree.square() - 1)
        nodes, vectors = torch.linalg.eigh(torch.diag(beta, diagonal=1) + torch.diag(beta, diagonal=-1))
        theta = torch.pi * (nodes + 1)
        self.register_buffer('directions', torch.stack((theta.cos(), theta.sin()), dim=-1).float())
        self.register_buffer('quadrature', (2 * torch.pi * vectors[0].square()).float())
        order = torch.arange(1, 66, dtype=torch.float32)
        self.register_buffer('coefficients', torch.cat((torch.ones(1), ((order - 2.5) / order).cumprod(dim=0))))

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        points, = inputs
        points = points.float()
        alpha = 1.5
        projection = points @ self.directions.mT
        norm2 = points.square().sum(dim=-1, keepdim=True)
        distance = projection + (projection.square() - norm2 + 1).clamp_min(0).sqrt()
        count = (32 * distance).ceil().long().clamp_min(1)
        step = distance / count
        k = torch.arange(self.coefficients.numel(), device=points.device)
        location = points[:, None, None, :] - (k - 1)[None, None, :, None] * step[..., None, None] * self.directions[None, :, None, :]
        squared_radius = location.square().sum(dim=-1)
        valid = (k <= count[..., None]) & (squared_radius <= 1)
        field = (1 - squared_radius).clamp_min(0).pow(1.75)
        weights = self.coefficients * self.quadrature[None, :, None] * step[..., None].pow(-alpha)
        left = (field * weights).masked_fill(~valid, 0).sum(dim=(1, 2))
        left = left * (math.gamma((1 - alpha) / 2) * math.gamma((2 + alpha) / 2) / (2 * math.pi ** 1.5))
        right = 2 ** alpha * math.gamma(2 + alpha / 2) * math.gamma(1 + alpha / 2)
        return left - right * (1 - (1 + alpha / 2) * norm2.squeeze(-1))
