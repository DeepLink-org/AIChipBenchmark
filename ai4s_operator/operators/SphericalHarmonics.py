"""SphericalHarmonics standalone KernelSwift-style benchmark.

Calls the cuEquivariance Torch operation with its fallback enabled where supported.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn
import cuequivariance as cue
import cuequivariance_torch as cuet

PROFILES = {'l2-256': {'nodes': 256, 'degree': 2}, 'l3-4096': {'nodes': 4096, 'degree': 3}}
DEFAULT_PROFILE = 'l2-256'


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
    return [torch.randn(profile["nodes"], 3, generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        self.operation = cuet.SphericalHarmonics(list(range(self.profile["degree"] + 1)), normalize=True, use_fallback=True)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        return self.operation(*inputs)
