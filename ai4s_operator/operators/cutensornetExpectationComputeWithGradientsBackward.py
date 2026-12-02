"""cutensornetExpectationComputeWithGradientsBackward standalone KernelSwift-style benchmark.

Differentiates a normalized three-site MPS observable for one selected tensor.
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
    a = torch.randn(2, bond, generator=generator)
    b = torch.randn(bond, 2, bond, generator=generator)
    c = torch.randn(bond, 2, generator=generator)
    return [a, b, c, torch.diag(torch.tensor([1.0, -1.0]))]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        a, b, c, observable = inputs
        with torch.enable_grad():
            variable = b.detach().requires_grad_(True)
            state = torch.einsum("ia,ajb,bk->ijk", a, variable, c)
            energy = torch.einsum("ijk,jm,imk->", state.conj(), observable, state) / state.abs().square().sum()
            return torch.autograd.grad(energy, variable)[0]
