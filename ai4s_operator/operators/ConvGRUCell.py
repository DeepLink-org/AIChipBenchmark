"""ConvGRUCell

Source: https://github.com/PaddlePaddle/PaddleScience/blob/c0c71321b334dc2c7aa37e56821b7aaf0a1889dd/ppsci/arch/dgmr.py#L1059
Original DGMR recurrent update using spectrally normalized convolution, read and update gates, and a ReLU candidate.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'grid-16': {'size': 16, 'channels': 8}, 'grid-48': {'size': 48, 'channels': 16}}
DEFAULT_PROFILE = 'grid-16'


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
    c, n = profile["channels"], profile["size"]
    return [torch.randn(2, c, n, n, generator=generator) for _ in range(2)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        c = self.profile["channels"]
        def projection():
            return nn.utils.parametrizations.spectral_norm(nn.Conv2d(2*c, c, 3, padding=1), eps=1e-4)
        self.read, self.update, self.output = projection(), projection(), projection()

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, previous = inputs
        joined = torch.cat((x, previous), dim=1)
        read = self.read(joined).sigmoid()
        update = self.update(joined).sigmoid()
        candidate = self.output(torch.cat((x, read * previous), dim=1)).relu()
        result = update * previous + (1 - update) * candidate
        return result, result
