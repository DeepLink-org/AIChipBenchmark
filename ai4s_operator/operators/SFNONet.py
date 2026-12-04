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

"""SFNONet

Implementation: https://github.com/PaddlePaddle/PaddleScience/blob/c0c71321b334dc2c7aa37e56821b7aaf0a1889dd/ppsci/arch/sfnonet.py#L390
Profile source: https://github.com/PaddlePaddle/PaddleScience/blob/c0c71321b334dc2c7aa37e56821b7aaf0a1889dd/examples/neuraloperator/conf/sfno_swe_pretrain.yaml#L34
Uses the official spherical shallow-water pretraining configuration. Includes the documented grid sizes, channels, retained modes, four residual blocks and group normalization; inputs and parameters are synthetic.
"""

from __future__ import annotations

import torch
from torch import nn
import math

PROFILES = {'official-32x64': {'batch': 4, 'shape': (32, 64), 'modes': (32, 32), 'channels': 3, 'width': 32, 'layers': 4}, 'official-64x128': {'batch': 10, 'shape': (64, 128), 'modes': (32, 32), 'channels': 3, 'width': 32, 'layers': 4}}
DEFAULT_PROFILE = 'official-32x64'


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
    return [torch.randn(profile['batch'], profile['channels'], *profile['shape'], generator=generator)]


class FourierLayer(nn.Module):
    def __init__(self, channels, modes, spherical):
        super().__init__()
        self.spherical = spherical
        shape = (channels, channels, modes[0]) if spherical else (channels, channels, modes[0], modes[1] // 2 + 1)
        self.real = nn.Parameter(torch.randn(shape) * channels ** -0.5)
        self.imag = nn.Parameter(torch.randn(shape) * channels ** -0.5)
        self.bias = nn.Parameter(torch.randn(1, channels, 1, 1) * channels ** -0.5)
        self.skip = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm = nn.GroupNorm(1, channels)

    def forward(self, x, analysis, synthesis):
        weights = torch.complex(self.real, self.imag)
        if self.spherical:
            longitudinal = (2 * torch.pi) * torch.fft.rfft(x, dim=-1, norm='forward')[..., :analysis.size(0)]
            coefficients = torch.einsum('bikm,mlk->bilm', longitudinal, analysis.to(longitudinal.dtype))
            coefficients = torch.einsum('bilm,iol->bolm', coefficients, weights)
            spectrum = torch.einsum('bolm,mlk->bokm', coefficients, synthesis.to(coefficients.dtype))
            spectral = torch.fft.irfft(spectrum, n=x.size(-1), dim=-1, norm='forward')
        else:
            spectrum = torch.fft.fftshift(torch.fft.rfft2(x, norm='forward'), dim=-2)
            h, w = weights.shape[-2:]
            offset = (spectrum.size(-2) - h) // 2
            output = torch.zeros_like(spectrum)
            output[:, :, offset:offset + h, :w] = torch.einsum('bihw,iohw->bohw', spectrum[:, :, offset:offset + h, :w], weights)
            spectral = torch.fft.irfft2(torch.fft.fftshift(output, dim=-2), s=x.shape[-2:], norm='forward')
        return self.norm(spectral + self.bias) + self.skip(x)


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
        width = self.profile['width']
        self.layers = nn.ModuleList(FourierLayer(width, self.profile['modes'], True) for _ in range(self.profile['layers']))
        self.lifting = nn.Sequential(nn.Conv2d(3, 256, 1), nn.GELU(), nn.Conv2d(256, width, 1))
        self.projection = nn.Sequential(nn.Conv2d(width, 64, 1), nn.GELU(), nn.Conv2d(64, 3, 1))
        degrees, orders = self.profile['modes']
        synthesis, analysis = latitude_basis(self.profile['shape'][0], degrees, orders // 2)
        self.register_buffer('analysis', analysis)
        self.register_buffer('synthesis', synthesis)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, = inputs
        x = self.lifting(x)
        for i, layer in enumerate(self.layers):
            x = layer(x, self.analysis, self.synthesis)
            if i < len(self.layers) - 1:
                x = torch.nn.functional.gelu(x)
        return self.projection(x)
