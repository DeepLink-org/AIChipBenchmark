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

"""SDFMesh

Source: https://github.com/PaddlePaddle/PaddleScience/blob/c0c71321b334dc2c7aa37e56821b7aaf0a1889dd/ppsci/geometry/mesh.py#L833
Computes the signed distance to the benchmark box and applies the source strictly negative SDF predicate to the supplied positive-inside callback.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'points-256': {'count': 256}, 'points-8192': {'count': 8192}}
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
    return [3 * torch.rand(profile["count"], 3, generator=generator) - 1.5]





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
        offset = points.abs() - 1
        outside_distance = offset.clamp_min(0).norm(dim=-1)
        inside_distance = offset.amax(dim=-1).clamp_max(0)
        signed_distance = -(outside_distance + inside_distance)
        return signed_distance < 0
