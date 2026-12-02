"""SpectralConv3d standalone KernelSwift-style benchmark.

Calls the upstream Torch layer directly with synthetic inputs.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn
from physicsnemo.nn.module.spectral_layers import SpectralConv3d

PROFILES = {'small-grid': {'grid': (16, 16, 16), 'channels': 4, 'modes': 3}, 'expanded-grid': {'grid': (32, 32, 32), 'channels': 8, 'modes': 4}}
DEFAULT_PROFILE = 'small-grid'


def get_profile(profile_name=None):
    profile_name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[profile_name])
    except KeyError as exc:
        raise ValueError(f"unknown profile {profile_name!r}; choose from {tuple(PROFILES)}") from exc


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
        channels = self.profile["channels"]
        modes = (self.profile["modes"],) * 3
        self.operation = SpectralConv3d(channels, channels, *modes)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        return self.operation(*inputs)
