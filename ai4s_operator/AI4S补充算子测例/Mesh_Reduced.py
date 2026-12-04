# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Mesh_Reduced

Implementation: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/physicsnemo/models/mesh_reduced/mesh_reduced.py#L214
Profile source: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/examples/cfd/vortex_shedding_mesh_reduced/README.md#L43
Source-defined geometric compression/reconstruction path of PhysicsNeMo Mesh_Reduced. Uses the documented three channels and 256 pivotal points, original LayerNorm before compression, and k=3 inverse-squared-distance interpolation in each direction. Inputs are synthetic mesh positions and encoder outputs. The two learned MeshGraphNet stacks surround this boundary.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'documented-256-pivotal': {'mesh_side': 32, 'pivotal_side': 16, 'channels': 3, 'k': 3}}
DEFAULT_PROFILE = 'documented-256-pivotal'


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
    p=profile
    side=torch.linspace(0,1,p['mesh_side'])
    positions=torch.cartesian_prod(side,side)
    coarse=torch.linspace(0.01,0.99,p['pivotal_side'])
    pivotal=torch.cartesian_prod(coarse,coarse)
    positions=positions+torch.rand(positions.shape,generator=generator)*1e-4
    pivotal=pivotal+torch.rand(pivotal.shape,generator=generator)*1e-4
    features=torch.randn(positions.size(0),p['channels'],generator=generator)
    return [features,positions,pivotal]


def project(values, source, target, k):
    with torch.no_grad():
        chosen=torch.cdist(target,source,compute_mode='donot_use_mm_for_euclid_dist').topk(k,largest=False).indices
        distance=(source[chosen]-target[:,None]).square().sum(dim=-1)
        weight=distance.clamp_min(1e-16).reciprocal()
    return ((values[chosen]*weight[...,None]).sum(dim=1)/weight.sum(dim=1,keepdim=True)).float()


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        self.norm=nn.LayerNorm(self.profile['channels'])

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        values,mesh,pivotal=inputs
        reduced=project(self.norm(values),mesh,pivotal,self.profile['k'])
        return reduced,project(reduced,pivotal,mesh,self.profile['k'])
