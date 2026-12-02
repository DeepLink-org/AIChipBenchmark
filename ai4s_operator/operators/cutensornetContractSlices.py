"""cutensornetContractSlices standalone KernelSwift-style benchmark.

Reference contraction of the selected internal index slices with accumulation.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'slice-4': {'bond': 24, 'slice': 4, 'width': 16}, 'slice-8': {'bond': 64, 'slice': 8, 'width': 32}}
DEFAULT_PROFILE = 'slice-4'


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
    width = profile["width"]
    bond = profile["bond"]
    shapes = ((width, bond), (bond, width), (width, width))
    return [torch.randn(shape, generator=generator, dtype=torch.float64) for shape in shapes]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        a, b, c = inputs
        section = self.profile["slice"]
        output = a.new_zeros(a.shape[0], c.shape[1])
        for begin in range(0, a.shape[1], section):
            end = begin + section
            output = output + (a[:, begin:end] @ b[begin:end]) @ c
        return output
