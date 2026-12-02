"""elementwise_tensor_product standalone KernelSwift-style benchmark.

Builds the exact cuEquivariance descriptor and evaluates the resulting segmented polynomial.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn
import cuequivariance as cue
import cuequivariance_torch as cuet

PROFILES = {'atoms-64': {'nodes': 64}, 'atoms-1024': {'nodes': 1024}}
DEFAULT_PROFILE = 'atoms-64'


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
    shape = (profile["nodes"], 16)
    return [torch.randn(shape, generator=generator), torch.randn(shape, generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        irreps = cue.Irreps("O3", "4x0e + 4x1o")
        descriptor = cue.descriptors.elementwise_tensor_product(irreps, irreps)
        self.operation = cuet.SegmentedPolynomial(descriptor.polynomial, method="naive")

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        return self.operation(list(inputs))[0]
