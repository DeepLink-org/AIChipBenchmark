# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""BatchNorm

Source: https://github.com/NVIDIA/cuEquivariance/blob/a95ec43ce79ea27db8b5aa52f5eb3f0446a3d0b2/cuequivariance_torch/cuequivariance_torch/layers/batchnorm.py#L26
Centers the scalar fields per sample and normalizes each irreducible component by its source mean-square norm.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'atoms-48': {'n': 48, 'mul': 4}, 'atoms-192': {'n': 192, 'mul': 8}}
DEFAULT_PROFILE = 'atoms-48'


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
    return [torch.randn((2, profile["n"], 4*profile["mul"]), generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        m = self.profile['mul']
        self.weight = nn.Parameter(torch.ones(2 * m))
        self.bias = nn.Parameter(torch.zeros(m))

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        features, = inputs
        m = self.profile['mul']
        scalars = features[..., :m]
        scalars = scalars - scalars.mean(dim=1, keepdim=True)
        vectors = features[..., m:].unflatten(-1, (m, 3))
        scalar_scale = (scalars.square().mean(dim=1, keepdim=True) + 1e-5).rsqrt() * self.weight[:m]
        vector_scale = (vectors.square().mean(dim=(1, 3), keepdim=True) + 1e-5).rsqrt() * self.weight[m:, None]
        return torch.cat((scalars * scalar_scale + self.bias, (vectors * vector_scale).flatten(-2)), dim=-1)
