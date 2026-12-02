"""cutensornetSamplerSample standalone KernelSwift-style benchmark.

Samples measured basis indices for a normalized three-site MPS.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn


PROFILES = {'64-shots': {'bond': 4, 'shots': 64}, '1024-shots': {'bond': 16, 'shots': 1024}}
DEFAULT_PROFILE = '64-shots'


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
    bond = profile["bond"]
    a = torch.randn(2, bond, generator=generator)
    b = torch.randn(bond, 2, bond, generator=generator)
    c = torch.randn(bond, 2, generator=generator)
    return [a, b, c, torch.rand(profile["shots"], generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        a, b, c, random = inputs
        state = torch.einsum("ia,ajb,bk->ijk", a, b, c).flatten()
        weights = state.abs().square()
        return torch.searchsorted((weights / weights.sum()).cumsum(0), random, right=True).clamp_max(weights.numel() - 1)
