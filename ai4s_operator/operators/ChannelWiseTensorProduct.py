# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""ChannelWiseTensorProduct

Source: https://github.com/NVIDIA/cuEquivariance/blob/a95ec43ce79ea27db8b5aa52f5eb3f0446a3d0b2/cuequivariance_torch/cuequivariance_torch/operations/tp_channel_wise.py#L30
Evaluates the pinned source contraction paths, Clebsch–Gordan coefficients and feature layouts as explicit Torch tensor operations.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'atoms-64': {'nodes': 64}, 'atoms-1024': {'nodes': 1024}}
DEFAULT_PROFILE = 'atoms-64'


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
    shape = (profile["nodes"], 16)
    return [torch.randn(shape, generator=generator), torch.randn(shape, generator=generator)]


_DESCRIPTOR = ([('ijk,...uv,...iu,...jv->...kuv', (16, 16, 48, 48, 48, 80),
   [([(0, 0, 16, (4, 4)), (1, 0, 4, (1, 4)), (2, 0, 4, (1, 4))], 0, 16),
    ([(0, 32, 48, (4, 4)), (1, 0, 4, (1, 4)), (2, 4, 16, (3, 4))], 2, 48),
    ([(0, 48, 64, (4, 4)), (1, 4, 16, (3, 4)), (2, 0, 4, (1, 4))], 3, 48),
    ([(0, 16, 32, (4, 4)), (1, 4, 16, (3, 4)), (2, 4, 16, (3, 4))], 1, 16),
    ([(0, 64, 80, (4, 4)), (1, 4, 16, (3, 4)), (2, 4, 16, (3, 4))], 4, 48),
    ([(0, 80, 96, (4, 4)), (1, 4, 16, (3, 4)), (2, 4, 16, (3, 4))], 5, 80)])],
 [[[[1.0]]],
  [[[0.9999999999999999, 0.0, 0.0], [0.0, 1.0000000000000002, 0.0], [0.0, 0.0, 0.9999999999999999]]],
  [[[0.9999999999999999, 0.0, 0.0]], [[0.0, 1.0000000000000002, 0.0]], [[0.0, 0.0, 0.9999999999999999]]],
  [[[0.5773502691896257], [0.0], [0.0]], [[0.0], [0.5773502691896258], [0.0]],
   [[0.0], [0.0], [0.5773502691896257]]],
  [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.7071067811865476], [0.0, -0.7071067811865476, 0.0]],
   [[0.0, 0.0, -0.7071067811865476], [0.0, 0.0, 0.0], [0.7071067811865476, 0.0, 0.0]],
   [[0.0, 0.7071067811865476, 0.0], [-0.7071067811865476, 0.0, 0.0], [0.0, 0.0, 0.0]]],
  [[[0.0, 0.0, -0.40824829046386296, 0.0, -0.7071067811865475], [0.0, 0.7071067811865476, 0.0, 0.0, 0.0],
    [0.7071067811865475, 0.0, 0.0, 0.0, 0.0]],
   [[0.0, 0.7071067811865476, 0.0, 0.0, 0.0], [0.0, 0.0, 0.8164965809277261, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.7071067811865476, 0.0]],
   [[0.7071067811865475, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.7071067811865476, 0.0],
    [0.0, 0.0, -0.40824829046386296, 0.0, 0.7071067811865475]]]])


def segmented_product(tensors, operations, coefficients):
    """Contract each source tensor-product path and sum into its output segment."""
    shape = torch.broadcast_shapes(*(x.shape[:-1] for x in tensors))
    outputs = []
    for formula, widths, paths in operations:
        segments = [tensors[-1].new_zeros((*shape, width)) for width in widths]
        for source_segments, output_segment, output_width in paths:
            coefficient = next(coefficients).to(tensors[-1])
            operands = []
            for source, start, stop, subshape in source_segments:
                tensor = tensors[source]
                operands.append(tensor[..., start:stop].reshape(tensor.shape[:-1] + subshape))
            part = torch.einsum(formula, coefficient, *operands)
            part = part.reshape(*shape, output_width) if operands else part.reshape(output_width).expand(*shape, output_width)
            segments[output_segment] = segments[output_segment] + part
        outputs.append(torch.cat(segments, dim=-1))
    return torch.stack(outputs, dim=0).sum(dim=0) if len(outputs) > 1 else outputs[0]


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        self.operations, coefficients = _DESCRIPTOR
        self.coefficient_names = []
        for i, values in enumerate(coefficients):
            key = f'coefficient_{i}'
            self.register_buffer(key, torch.tensor(values, dtype=torch.float64), persistent=False)
            self.coefficient_names.append(key)
        self.weight = nn.Parameter(torch.randn((1, 96)))

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        coefficients = (getattr(self, key) for key in self.coefficient_names)
        first, second = inputs
        tensors = (self.weight, first, second)
        output = segmented_product(tensors, self.operations, coefficients)
        return output
