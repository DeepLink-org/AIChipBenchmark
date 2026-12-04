# !/usr/bin/env python3
# Copyright (c) 2022 Institute for Quantum Computing, Baidu Inc. All Rights Reserved.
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

"""QuantumFisher

Source: https://github.com/PaddlePaddle/Quantum/blob/760c787f29e18db77ec6fba5e91da6166ae6599e/paddle_quantum/fisher.py#L29
Computes the RY/RZ circuit QFIM through the source four parameter shifts and state-vector fidelities. The final common CNOT chain preserves every overlap.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'2-qubits': {'qubits': 2}, '4-qubits': {'qubits': 4}}
DEFAULT_PROFILE = '2-qubits'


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
    return [torch.rand(profile["qubits"], 2, generator=generator, dtype=torch.float64)]


def qubit_states(angles):
    y, z = (angles / 2).unbind(dim=-1)
    return torch.stack((torch.exp(-1j * z) * y.cos(), torch.exp(1j * z) * y.sin()), dim=-1)


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        angles, = inputs
        flat = angles.flatten()
        count = flat.numel()
        pairs = torch.triu_indices(count, count, device=angles.device)
        axes = torch.eye(count, device=angles.device, dtype=angles.dtype)[pairs]
        sign = flat.new_tensor([[1, 1], [1, -1], [-1, 1], [-1, -1]])
        shift = torch.einsum('sp,ptc->tsc', sign, axes) * (torch.pi / 2)
        base = qubit_states(angles)
        shifted = qubit_states((flat + shift).view(*shift.shape[:2], -1, 2))
        fidelity = (shifted.conj() * base).sum(dim=-1).abs().square().prod(dim=-1)
        upper = -0.5 * (fidelity * sign.prod(dim=-1)).sum(dim=-1)
        result = flat.new_zeros((count, count))
        result[pairs[0], pairs[1]] = upper
        result[pairs[1], pairs[0]] = upper
        return result
