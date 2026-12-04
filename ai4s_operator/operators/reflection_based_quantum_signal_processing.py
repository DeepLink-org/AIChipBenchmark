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

"""reflection_based_quantum_signal_processing

Source: https://github.com/PaddlePaddle/Quantum/blob/760c787f29e18db77ec6fba5e91da6166ae6599e/paddle_quantum/qsvt/qsp.py#L396
Builds the complementary polynomial from companion-matrix roots and applies the source QSP degree-reduction recurrence. Converts the phases into the reflection convention.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'degree-1': {'degree': 1}, 'degree-3': {'degree': 3}}
DEFAULT_PROFILE = 'degree-1'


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
    coefficients = [0, 1] if profile['degree'] == 1 else [0, -3, 0, 4]
    return [torch.tensor(coefficients, dtype=torch.float64)]


def poly_mul(first, second):
    index = torch.arange(first.numel(), device=first.device)[:, None] + torch.arange(second.numel(), device=first.device)
    terms = first[:, None] * second
    return first.new_zeros(first.numel() + second.numel() - 1).index_add(0, index.flatten(), terms.flatten())


def trim(poly):
    nonzero = poly.abs() >= 0.001
    degree = torch.where(nonzero, torch.arange(poly.numel(), device=poly.device), 0).amax().item()
    return poly[:degree + 1]


def qsp_phases(coefficients):
    p = coefficients.to(torch.complex128)
    length = p.numel() - 1
    product = poly_mul(p, p.conj())
    square_poly = -product[::2].clone()
    square_poly[0] += 1
    leading = square_poly[-1]
    q = (-leading).sqrt().reshape(1)
    if length:
        companion = torch.diag(p.new_ones(length - 1), diagonal=-1)
        companion[:, -1] = -square_poly[:-1] / leading
        roots = torch.linalg.eigvals(companion)
        # NumPy's canonical root order is real part followed by imaginary part.
        roots = roots[roots.imag.argsort(stable=True)]
        roots = roots[roots.real.argsort(stable=True)]
        keep = ~(((roots.real - 1).abs() < 0.001) & (roots.imag.abs() < 0.001)) & (roots.abs() >= 0.001)
        for root in roots[keep][::2]:
            q = poly_mul(q, torch.stack((-root, p.new_zeros(()), p.new_ones(()))))
    if length % 2 == 0 and length:
        q = torch.nn.functional.pad(q, (1, 0))
    phases = coefficients.real.new_zeros(length + 1, dtype=torch.float64)
    i = length
    while p.numel() > 1:
        phase = (p[-1] / q[-1]).angle() / 2
        phase = torch.where(phase.abs() <= 1e-10, torch.pi, phase)
        phases[i] = phase
        exp = torch.exp(1j * phase)
        px = torch.nn.functional.pad(exp.conj() * p, (1, 0))
        qx = torch.nn.functional.pad(exp * q, (1, 0))
        q_comp = poly_mul(exp * q, p.new_tensor([1, 0, -1]))
        width = max(px.numel(), q_comp.numel())
        p_next = trim(torch.nn.functional.pad(px, (0, width - px.numel())) +
                      torch.nn.functional.pad(q_comp, (0, width - q_comp.numel())))
        p_scaled = exp.conj() * p
        width = max(qx.numel(), p_scaled.numel())
        q_next = trim(torch.nn.functional.pad(qx, (0, width - qx.numel())) -
                      torch.nn.functional.pad(p_scaled, (0, width - p_scaled.numel())))
        if p_next.numel() >= p.numel() and p_next.numel() >= 3 and p_next[-1].abs() < p_next[-3].abs():
            p_next = p_next[:-2]
        if q_next.numel() >= q.numel() > 1 and q_next.numel() >= 3 and q_next[-1].abs() < q_next[-3].abs():
            q_next = q_next[:-2]
        if p_next.numel() >= p.numel():
            raise ValueError('The polynomial does not admit this QSP completion')
        p, q = p_next, q_next
        i -= 1
    if i > 1:
        phases[1:i:2] = torch.pi / 2
        phases[2:i:2] = -torch.pi / 2
    phases[0] = p[0].angle()
    return phases


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        coefficients, = inputs
        phases = qsp_phases(coefficients)
        degree = coefficients.numel() - 1
        first = phases[:1] + phases[-1:] + (degree - 1) * torch.pi / 2
        return torch.cat((first, phases[1:-1] - torch.pi / 2))
