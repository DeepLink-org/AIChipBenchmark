"""cutensornetNetworkComputeGradientsBackward standalone KernelSwift-style benchmark.

Vector-Jacobian product of a representative three-tensor contraction.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn


PROFILES = {'open-8': {'size': 8, 'bond': 4}, 'open-24': {'size': 24, 'bond': 8}}
DEFAULT_PROFILE = 'open-8'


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
    size, bond = profile["size"], profile["bond"]
    return [*(torch.randn(size, bond, bond, generator=generator) for _ in range(3)),
            torch.randn(size, size, size, generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        a, b, c, upstream = inputs
        with torch.enable_grad():
            arguments = tuple(value.detach().requires_grad_(True) for value in (a, b, c))
            contracted = torch.einsum("aij,bjk,cki->abc", *arguments)
            return torch.autograd.grad(contracted, arguments, grad_outputs=upstream)
