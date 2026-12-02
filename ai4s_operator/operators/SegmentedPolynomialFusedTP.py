"""SegmentedPolynomialFusedTP standalone KernelSwift-style benchmark.

Dense reference of a segmented two-input polynomial with multiple contraction paths summed into each output segment.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'samples-128': {'samples': 128}, 'samples-2048': {'samples': 2048}}
DEFAULT_PROFILE = 'samples-128'


def get_profile(profile_name=None):
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[name])
    except KeyError as error:
        raise ValueError(f"unknown profile {name!r}; choose from {tuple(PROFILES)}") from error


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    n = profile["samples"]
    x = torch.randn(n, 3, 4, generator=generator)
    y = torch.randn(n, 3, 4, generator=generator)
    paths = torch.randn(2, 3, 3, 4, 4, 4, generator=generator) * 0.125
    return [x, y, paths]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, y, paths = inputs
        return torch.einsum("nsi,ntj,ostijk->nok", x, y, paths).flatten(1)
