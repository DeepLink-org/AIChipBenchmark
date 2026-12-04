"""FFT_for_Period

Source: https://github.com/PaddlePaddle/PaddleScience/blob/c0c71321b334dc2c7aa37e56821b7aaf0a1889dd/ppsci/arch/stafnet.py#L217
STAFNet frequency-to-period calculation with the original DC suppression and amplitude gathering.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'length-96': {'length': 96, 'top': 3}, 'length-384': {'length': 384, 'top': 3}}
DEFAULT_PROFILE = 'length-96'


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
    n = profile["length"]
    t = torch.arange(n, dtype=torch.float32)
    signal = 3 * torch.sin(torch.pi * t/6) + 2 * torch.cos(torch.pi * t/12) + torch.sin(torch.pi * t/4)
    return [signal[None, :, None] + 0.04 * torch.randn(3, n, 4, generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        self.top = self.profile["top"]

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, = inputs
        amplitude = torch.fft.rfft(x, dim=1).abs().mean(dim=-1)
        score = amplitude.mean(dim=0)
        score[0] = 0
        bins = score.topk(self.top).indices
        return x.shape[1] // bins, amplitude.index_select(1, bins)
