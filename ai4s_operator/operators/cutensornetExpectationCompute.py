"""cutensornetExpectationCompute standalone KernelSwift-style benchmark.

Expected value of a single-site operator in a normalized three-site matrix-product state.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn


PROFILES = {'bond-4': {'bond': 4}, 'bond-16': {'bond': 16}}
DEFAULT_PROFILE = 'bond-4'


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
    return [torch.randn(2, bond, generator=generator), torch.randn(bond, 2, bond, generator=generator),
            torch.randn(bond, 2, generator=generator), torch.diag(torch.tensor([1.0, -1.0]))]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        a, b, c, observable = inputs
        state = torch.einsum("ia,ajb,bk->ijk", a, b, c)
        return torch.einsum("ijk,jm,imk->", state.conj(), observable, state) / state.abs().square().sum()
