"""FactorizedSpectralConv3d

Source: https://github.com/PaddlePaddle/PaddleScience/blob/c0c71321b334dc2c7aa37e56821b7aaf0a1889dd/ppsci/arch/fno_block.py#L921
Executes the source real FFT, retained corner contractions and inverse transform. The pinned source constructs dense real and imaginary Fourier parameters for this configuration.
"""

from __future__ import annotations

import torch
from torch import nn
import itertools

PROFILES = {'small-grid': {'grid': (16, 16, 16), 'channels': 4, 'modes': 4}, 'expanded-grid': {'grid': (32, 32, 32), 'channels': 8, 'modes': 6}}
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





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        channels = self.profile['channels']
        modes = self.profile['modes']
        self.modes = (modes,) * 2 + (modes // 2 + 1,)
        shape = (channels, channels, *self.modes)
        scale = channels ** -0.5
        self.weight_real = nn.Parameter(torch.randn(shape) * scale)
        self.weight_imag = nn.Parameter(torch.randn(shape) * scale)
        self.bias = nn.Parameter(torch.randn((1, channels) + (1,) * 3) * scale)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        grid, = inputs
        axes = tuple(range(2, grid.ndim))
        spectrum = torch.fft.rfftn(grid, dim=axes)
        output = torch.zeros_like(spectrum)
        weight = torch.complex(self.weight_real, self.weight_imag).to(dtype=spectrum.dtype)
        channels = (slice(None), slice(None))
        last = (slice(self.modes[-1]),)
        for corner in itertools.product((False, True), repeat=len(self.modes) - 1):
            ranges = tuple((slice((-mode) // 2, None), slice(mode // 2)) for mode in self.modes[:-1])
            data_slices = channels + tuple(bounds[not negative] for bounds, negative in zip(ranges, corner)) + last
            weight_slices = channels + tuple(bounds[negative] for bounds, negative in zip(ranges, corner)) + last
            output[data_slices] = torch.einsum('bi...,io...->bo...', spectrum[data_slices], weight[weight_slices])
        return torch.fft.irfftn(output, s=grid.shape[2:], dim=axes) + self.bias
