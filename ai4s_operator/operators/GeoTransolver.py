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

"""GeoTransolver

Implementation: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/physicsnemo/models/geotransolver/context_projector.py#L192
Profile source: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/test/models/geotransolver/test_geometry_features.py#L28
GeoTransolver unstructured geometry tokenizer with the official geometry feature fixture. The standard no-TE, no-Transolver++ slice projection is verified independently. The benchmark boundary is the geometry tokens before FLARE blocks and the output head.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-geometry-2x13': {'batch': 2, 'tokens': 13, 'dim': 3, 'hidden': 16, 'heads': 4, 'slices': 4}, 'official-projector-2x100': {'batch': 2, 'tokens': 100, 'dim': 64, 'hidden': 64, 'heads': 4, 'slices': 8}}
DEFAULT_PROFILE = 'official-geometry-2x13'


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
    if profile['dim'] == 3:
        generator.manual_seed(4)
    return [torch.randn(profile['batch'], profile['tokens'], profile['dim'], generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        p = self.profile
        self.heads = p['heads']
        self.head_dim = p['hidden'] // self.heads
        self.in_project_x = nn.Linear(p['dim'], p['hidden'])
        self.in_project_fx = nn.Linear(p['dim'], p['hidden'])
        self.in_project_slice = nn.Linear(self.head_dim, p['slices'])
        self.temperature = nn.Parameter(torch.full((1, 1, self.heads, 1), 0.5))

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        geometry, = inputs
        batch, count, _ = geometry.shape
        query = self.in_project_x(geometry).reshape(batch, count, self.heads, self.head_dim)
        value = self.in_project_fx(geometry).reshape(batch, count, self.heads, self.head_dim)
        weights = (self.in_project_slice(query) / self.temperature.clamp(0.5, 5)).softmax(dim=-1)
        normalized = weights / (weights.sum(dim=1, keepdim=True) + 1e-2)
        return normalized.permute(0, 2, 3, 1) @ value.permute(0, 2, 1, 3)
