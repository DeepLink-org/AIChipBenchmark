"""AFNO2DLayer standalone KernelSwift-style benchmark.

Calls the upstream Torch layer directly with synthetic inputs.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn
from physicsnemo.nn.module.afno_layers import AFNO2DLayer

PROFILES = {'grid-16': {'grid': 16, 'width': 32}, 'grid-64': {'grid': 64, 'width': 64}}
DEFAULT_PROFILE = 'grid-16'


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
    return [torch.randn(1, profile["grid"], profile["grid"], profile["width"], generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        self.operation = AFNO2DLayer(self.profile["width"], num_blocks=4)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        return self.operation(*inputs)
