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

"""SphericalHarmonics

Source: https://github.com/NVIDIA/cuEquivariance/blob/a95ec43ce79ea27db8b5aa52f5eb3f0446a3d0b2/cuequivariance_jax/cuequivariance_jax/nnx.py#L141
Evaluates the pinned source contraction paths, Clebsch–Gordan coefficients and feature layouts as explicit Torch tensor operations.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'l2-256': {'nodes': 256, 'degree': 2}, 'l3-4096': {'nodes': 4096, 'degree': 3}}
DEFAULT_PROFILE = 'l2-256'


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
    return [torch.randn(profile["nodes"], 3, generator=generator)]


_DESCRIPTORS = {2: ([('->...', (1, 1, 1, 1, 1, 1, 1, 1, 1), [([], 0, 1)]),
      (',...->...', (1, 1, 1, 1, 1, 1, 1, 1, 1),
       [([(0, 0, 1, ())], 1, 1), ([(0, 1, 2, ())], 2, 1), ([(0, 2, 3, ())], 3, 1)]),
      (',...,...->...', (1, 1, 1, 1, 1, 1, 1, 1, 1),
       [([(0, 0, 1, ()), (0, 0, 1, ())], 6, 1), ([(0, 0, 1, ()), (0, 0, 1, ())], 8, 1),
        ([(0, 0, 1, ()), (0, 1, 2, ())], 5, 1), ([(0, 0, 1, ()), (0, 2, 3, ())], 4, 1),
        ([(0, 1, 2, ()), (0, 0, 1, ())], 5, 1), ([(0, 1, 2, ()), (0, 1, 2, ())], 6, 1),
        ([(0, 1, 2, ()), (0, 2, 3, ())], 7, 1), ([(0, 2, 3, ()), (0, 0, 1, ())], 4, 1),
        ([(0, 2, 3, ()), (0, 1, 2, ())], 7, 1), ([(0, 2, 3, ()), (0, 2, 3, ())], 6, 1),
        ([(0, 2, 3, ()), (0, 2, 3, ())], 8, 1)])],
     [1.0, 1.7320508075688772, 1.7320508075688772, 1.7320508075688772, -1.118033988749895,
      -1.9364916731037085, 1.9364916731037085, 1.9364916731037085, 1.9364916731037085, 2.23606797749979,
      1.9364916731037085, 1.9364916731037085, 1.9364916731037085, -1.118033988749895, 1.9364916731037085]),
 3: ([('->...', (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1), [([], 0, 1)]),
      (',...->...', (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
       [([(0, 0, 1, ())], 1, 1), ([(0, 1, 2, ())], 2, 1), ([(0, 2, 3, ())], 3, 1)]),
      (',...,...->...', (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
       [([(0, 0, 1, ()), (0, 0, 1, ())], 6, 1), ([(0, 0, 1, ()), (0, 0, 1, ())], 8, 1),
        ([(0, 0, 1, ()), (0, 1, 2, ())], 5, 1), ([(0, 0, 1, ()), (0, 2, 3, ())], 4, 1),
        ([(0, 1, 2, ()), (0, 0, 1, ())], 5, 1), ([(0, 1, 2, ()), (0, 1, 2, ())], 6, 1),
        ([(0, 1, 2, ()), (0, 2, 3, ())], 7, 1), ([(0, 2, 3, ()), (0, 0, 1, ())], 4, 1),
        ([(0, 2, 3, ()), (0, 1, 2, ())], 7, 1), ([(0, 2, 3, ()), (0, 2, 3, ())], 6, 1),
        ([(0, 2, 3, ()), (0, 2, 3, ())], 8, 1)]),
      (',...,...,...->...', (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
       [([(0, 0, 1, ()), (0, 0, 1, ()), (0, 0, 1, ())], 9, 1),
        ([(0, 0, 1, ()), (0, 0, 1, ()), (0, 0, 1, ())], 11, 1),
        ([(0, 0, 1, ()), (0, 0, 1, ()), (0, 1, 2, ())], 12, 1),
        ([(0, 0, 1, ()), (0, 0, 1, ()), (0, 1, 2, ())], 14, 1),
        ([(0, 0, 1, ()), (0, 0, 1, ()), (0, 2, 3, ())], 13, 1),
        ([(0, 0, 1, ()), (0, 0, 1, ()), (0, 2, 3, ())], 15, 1),
        ([(0, 0, 1, ()), (0, 1, 2, ()), (0, 0, 1, ())], 12, 1),
        ([(0, 0, 1, ()), (0, 1, 2, ()), (0, 0, 1, ())], 14, 1),
        ([(0, 0, 1, ()), (0, 1, 2, ()), (0, 1, 2, ())], 11, 1),
        ([(0, 0, 1, ()), (0, 1, 2, ()), (0, 2, 3, ())], 10, 1),
        ([(0, 0, 1, ()), (0, 2, 3, ()), (0, 0, 1, ())], 13, 1),
        ([(0, 0, 1, ()), (0, 2, 3, ()), (0, 0, 1, ())], 15, 1),
        ([(0, 0, 1, ()), (0, 2, 3, ()), (0, 1, 2, ())], 10, 1),
        ([(0, 0, 1, ()), (0, 2, 3, ()), (0, 2, 3, ())], 9, 1),
        ([(0, 0, 1, ()), (0, 2, 3, ()), (0, 2, 3, ())], 11, 1),
        ([(0, 1, 2, ()), (0, 0, 1, ()), (0, 0, 1, ())], 12, 1),
        ([(0, 1, 2, ()), (0, 0, 1, ()), (0, 0, 1, ())], 14, 1),
        ([(0, 1, 2, ()), (0, 0, 1, ()), (0, 1, 2, ())], 11, 1),
        ([(0, 1, 2, ()), (0, 0, 1, ()), (0, 2, 3, ())], 10, 1),
        ([(0, 1, 2, ()), (0, 1, 2, ()), (0, 0, 1, ())], 11, 1),
        ([(0, 1, 2, ()), (0, 1, 2, ()), (0, 1, 2, ())], 12, 1),
        ([(0, 1, 2, ()), (0, 1, 2, ()), (0, 2, 3, ())], 13, 1),
        ([(0, 1, 2, ()), (0, 2, 3, ()), (0, 0, 1, ())], 10, 1),
        ([(0, 1, 2, ()), (0, 2, 3, ()), (0, 1, 2, ())], 13, 1),
        ([(0, 1, 2, ()), (0, 2, 3, ()), (0, 2, 3, ())], 12, 1),
        ([(0, 1, 2, ()), (0, 2, 3, ()), (0, 2, 3, ())], 14, 1),
        ([(0, 2, 3, ()), (0, 0, 1, ()), (0, 0, 1, ())], 13, 1),
        ([(0, 2, 3, ()), (0, 0, 1, ()), (0, 0, 1, ())], 15, 1),
        ([(0, 2, 3, ()), (0, 0, 1, ()), (0, 1, 2, ())], 10, 1),
        ([(0, 2, 3, ()), (0, 0, 1, ()), (0, 2, 3, ())], 9, 1),
        ([(0, 2, 3, ()), (0, 0, 1, ()), (0, 2, 3, ())], 11, 1),
        ([(0, 2, 3, ()), (0, 1, 2, ()), (0, 0, 1, ())], 10, 1),
        ([(0, 2, 3, ()), (0, 1, 2, ()), (0, 1, 2, ())], 13, 1),
        ([(0, 2, 3, ()), (0, 1, 2, ()), (0, 2, 3, ())], 12, 1),
        ([(0, 2, 3, ()), (0, 1, 2, ()), (0, 2, 3, ())], 14, 1),
        ([(0, 2, 3, ()), (0, 2, 3, ()), (0, 0, 1, ())], 9, 1),
        ([(0, 2, 3, ()), (0, 2, 3, ()), (0, 0, 1, ())], 11, 1),
        ([(0, 2, 3, ()), (0, 2, 3, ()), (0, 1, 2, ())], 12, 1),
        ([(0, 2, 3, ()), (0, 2, 3, ()), (0, 1, 2, ())], 14, 1),
        ([(0, 2, 3, ()), (0, 2, 3, ()), (0, 2, 3, ())], 13, 1),
        ([(0, 2, 3, ()), (0, 2, 3, ()), (0, 2, 3, ())], 15, 1)])],
     [1.0, 1.7320508075688772, 1.7320508075688772, 1.7320508075688772, -1.118033988749895,
      -1.9364916731037085, 1.9364916731037085, 1.9364916731037085, 1.9364916731037085, 2.23606797749979,
      1.9364916731037085, 1.9364916731037085, 1.9364916731037085, -1.118033988749895, 1.9364916731037085,
      -2.091650066335189, -1.6201851746019653, -1.3228756555322954, -1.707825127659933, -0.5400617248673217,
      -2.091650066335189, -1.3228756555322954, -1.707825127659933, 2.160246899469287, 1.707825127659933,
      -0.5400617248673217, -2.091650066335189, 1.707825127659933, 2.091650066335189, -0.5400617248673217,
      -1.3228756555322954, -1.707825127659933, 2.160246899469287, 1.707825127659933, 2.160246899469287,
      2.6457513110645907, 2.160246899469287, 1.707825127659933, 2.160246899469287, -1.3228756555322954,
      1.707825127659933, -0.5400617248673217, -2.091650066335189, 1.707825127659933, 2.091650066335189,
      -0.5400617248673217, 1.707825127659933, 2.160246899469287, -1.3228756555322954, 1.707825127659933,
      2.091650066335189, -0.5400617248673217, -1.3228756555322954, 1.707825127659933, -1.6201851746019653,
      2.091650066335189])}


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
        self.operations, coefficients = _DESCRIPTORS[self.profile['degree']]
        self.coefficient_names = []
        for i, values in enumerate(coefficients):
            key = f'coefficient_{i}'
            self.register_buffer(key, torch.tensor(values, dtype=torch.float64), persistent=False)
            self.coefficient_names.append(key)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        coefficients = (getattr(self, key) for key in self.coefficient_names)
        vectors, = inputs
        tensors = (torch.nn.functional.normalize(vectors, dim=-1),)
        output = segmented_product(tensors, self.operations, coefficients)
        return output
