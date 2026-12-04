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

"""GeoConvOut

Implementation: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/physicsnemo/models/domino/geometry_rep.py#L70
Profile source: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/test/models/domino/test_domino_geometry_rep.py#L28
Ports the official DoMINO geometry projection tests using the 32-cubed grid, eight neighbors, and both of the documented activation and encoding choices.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-relu': {'batch': 1, 'grid': (32, 32, 32), 'neighbors': 8, 'base': 32, 'output': 8, 'modes': 5, 'act': 'relu', 'fourier': False}, 'official-relu-fourier': {'batch': 1, 'grid': (32, 32, 32), 'neighbors': 8, 'base': 32, 'output': 8, 'modes': 5, 'act': 'relu', 'fourier': True}, 'official-gelu': {'batch': 1, 'grid': (32, 32, 32), 'neighbors': 8, 'base': 32, 'output': 8, 'modes': 5, 'act': 'gelu', 'fourier': False}, 'official-gelu-fourier': {'batch': 1, 'grid': (32, 32, 32), 'neighbors': 8, 'base': 32, 'output': 8, 'modes': 5, 'act': 'gelu', 'fourier': True}}
DEFAULT_PROFILE = 'official-relu'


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
    nx, ny, nz = profile['grid']
    return [torch.randn(profile['batch'], nx * ny * nz, profile['neighbors'], 3, generator=generator),
            torch.randn(profile['batch'], nx, ny, nz, 3, generator=generator)]


def fourier_encode(coords: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Vectorized Fourier feature encoding

    Args:
        coords: Tensor containing coordinates, of shape (batch_size, D)
        freqs: Tensor containing frequencies, of shape (F,) (num frequencies)

    Returns:
        Tensor containing Fourier features, of shape (batch_size, D * 2 * F)
    """

    D = coords.shape[-1]
    F = freqs.shape[0]

    freqs = freqs[None, None, :, None]  # reshape to [*, F, 1] for broadcasting

    coords = coords.unsqueeze(-2)  # [*, 1, D]
    scaled = (coords * freqs).reshape(*coords.shape[:-2], D * F)  # [*, D, F]
    features = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1)  # [*, D, 2F]

    return features.reshape(*coords.shape[:-2], D * 2 * F)  # [*, D * 2F]


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        profile = self.profile
        encoded = 1 + 2 * profile['modes'] if profile['fourier'] else 1
        activation = nn.ReLU if profile['act'] == 'relu' else nn.GELU
        base = profile['base']
        self.mlp = nn.Sequential(nn.Linear(3 * profile['neighbors'] * encoded, base), activation(),
                                 nn.Linear(base, base // 2), activation(), nn.Linear(base // 2, profile['output']))
        self.register_buffer('freqs', torch.linspace(0, torch.pi, profile['modes']).exp())

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        points, grid = inputs
        facets = points.flatten(-2)
        if self.profile['fourier']:
            facets = torch.cat((facets, fourier_encode(facets, self.freqs)), dim=-1)
        features = self.mlp(facets).tanh()
        return features.reshape(grid.shape[0], *grid.shape[1:4], self.profile['output']).moveaxis(-1, 1)
