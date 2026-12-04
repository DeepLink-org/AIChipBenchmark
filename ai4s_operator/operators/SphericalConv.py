# coding=utf-8

# SPDX-FileCopyrightText: Copyright (c) 2022 The torch-harmonics Authors. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""SphericalConv

Source: https://github.com/PaddlePaddle/PaddleScience/blob/c0c71321b334dc2c7aa37e56821b7aaf0a1889dd/ppsci/arch/sfnonet.py#L321
Implements the source SFNO real spherical harmonic transform and degree-wise Fourier weights through longitude FFT, latitude quadrature and inverse synthesis.
"""

from __future__ import annotations

import torch
from torch import nn
import math

PROFILES = {'small-grid': {'grid': (16, 32), 'channels': 4, 'modes': 4}, 'expanded-grid': {'grid': (32, 64), 'channels': 8, 'modes': 6}}
DEFAULT_PROFILE = 'small-grid'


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
    return [torch.randn(1, profile["channels"], *profile["grid"], generator=generator)]


def latitude_basis(n, degrees, orders):
    size = n - 1
    latitude = torch.linspace(0, torch.pi, n, dtype=torch.float64).cos()
    odd = torch.arange(1, size, 2, dtype=torch.float64)
    l = odd.numel()
    m = size - l
    v = torch.cat((2 / odd / (odd - 2), 1 / odd[-1:], torch.zeros(m, dtype=torch.float64)))
    v = -v[:-1] - v[1:].flip(0)
    g = v.new_full((size,), -1)
    g[l] += size
    g[m] += size
    weights = torch.fft.ifft(v + g / (size ** 2 - 1 + size % 2)).real
    weights = torch.cat((weights, weights[:1]))

    p = latitude.new_zeros((degrees, degrees, n))
    p[0, 0] = 1 / math.sqrt(4 * torch.pi)
    for degree in range(1, degrees):
        p[degree - 1, degree] = math.sqrt(2 * degree + 1) * latitude * p[degree - 1, degree - 1]
        p[degree, degree] = ((2 * degree + 1) * (1 - latitude.square()) / (2 * degree)).sqrt() * p[degree - 1, degree - 1]
        for order in range(degree - 1):
            a = (4 * degree ** 2 - 1) / (degree ** 2 - order ** 2)
            b = ((degree - 1) ** 2 - order ** 2) / (4 * (degree - 1) ** 2 - 1)
            p[order, degree] = math.sqrt(a) * (latitude * p[order, degree - 1] - math.sqrt(b) * p[order, degree - 2])
    p[1::2] *= -1
    p = p[:orders]
    return p.float(), (p * weights).float()


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        height, width = self.profile['grid']
        degrees = self.profile['modes']
        self.orders = degrees // 2
        channels = self.profile['channels']
        scale = channels ** -0.5
        shape = (channels, channels, degrees)
        self.weight_real = nn.Parameter(scale * torch.randn(shape))
        self.weight_imag = nn.Parameter(scale * torch.randn(shape))
        self.bias = nn.Parameter(scale * torch.randn(1, channels, 1, 1))
        synthesis, analysis = latitude_basis(height, degrees, self.orders)
        self.register_buffer('synthesis', synthesis)
        self.register_buffer('analysis', analysis)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        grid, = inputs
        longitude = (2 * torch.pi) * torch.fft.rfft(grid, dim=-1, norm='forward')[..., :self.orders]
        coefficients = torch.einsum('bikm,mlk->bilm', longitude, self.analysis.to(longitude.dtype))
        weight = torch.complex(self.weight_real, self.weight_imag).to(coefficients.dtype)
        filtered = torch.einsum('bilm,iol->bolm', coefficients, weight)
        spectrum = torch.einsum('bolm,mlk->bokm', filtered, self.synthesis.to(filtered.dtype))
        return torch.fft.irfft(spectrum, n=grid.shape[-1], dim=-1, norm='forward') + self.bias
