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

"""ChipDeepONets

Source: https://github.com/PaddlePaddle/PaddleScience/blob/c0c71321b334dc2c7aa37e56821b7aaf0a1889dd/ppsci/arch/chip_deeponets.py#L28
PaddleScience's paired branch-trunk dot product with bias and final trunk activation. The chip case includes boundary and boundary-type branches.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'sensors-32': {'sensors': 32}, 'sensors-128': {'sensors': 128}}
DEFAULT_PROFILE = 'sensors-32'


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
    n = profile["sensors"]
    features = [torch.randn(16, n, generator=generator), torch.rand(16, 2, generator=generator)]
    features += [torch.randn(16, n, generator=generator), torch.randn(16, 4, generator=generator)]
    return features





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        n = self.profile["sensors"]
        def branch(width):
            return nn.Sequential(nn.Linear(width, 32), nn.Tanh(), nn.Linear(32, 24))
        self.source = branch(n)
        self.trunk = branch(2)
        self.bias = nn.Parameter(torch.zeros(1))
        self.boundary = branch(n)
        self.boundary_type = branch(4)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        source, point = inputs[:2]
        features = self.source(source) * self.trunk(point).tanh()
        features = features * self.boundary(inputs[2]) * self.boundary_type(inputs[3])
        return features.sum(dim=1, keepdim=True) + self.bias
