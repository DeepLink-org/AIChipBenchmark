"""AFNO3DLayer standalone KernelSwift-style benchmark.

Calls the upstream Torch layer directly with synthetic inputs.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn
from physicsnemo.models.dpot.dpot3d import AFNO3DLayer

PROFILES = {'grid-12x12x8': {'grid': (12, 12, 8), 'width': 16, 'modes': 4}, 'grid-24x24x12': {'grid': (24, 24, 12), 'width': 32, 'modes': 6}}
DEFAULT_PROFILE = 'grid-12x12x8'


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
    return [torch.randn(1, profile["width"], *profile["grid"], generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        self.operation = AFNO3DLayer(width=self.profile["width"], num_blocks=4,
                                               modes=self.profile["modes"], temporal_modes=self.profile["modes"],
                                               channel_first=True)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        return self.operation(*inputs)
