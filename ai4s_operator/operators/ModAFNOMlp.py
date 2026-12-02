"""ModAFNOMlp standalone KernelSwift-style benchmark.

ModAFNO feed-forward channel update with condition-dependent affine modulation.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'grid-16': {'side': 16, 'channels': 8, 'fraction': 1.0}, 'grid-32': {'side': 32, 'channels': 16, 'fraction': 0.55}}
DEFAULT_PROFILE = 'grid-16'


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
    side, c = profile["side"], profile["channels"]
    def rand(*shape):
        return torch.randn(shape, generator=generator)
    return [rand(2, side, side, c), rand(2, 6), 0.2 * rand(c, 2*c), 0.2 * rand(2*c, c), 0.2 * rand(6, 4*c)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        field, condition, w_in, w_out, modulation = inputs
        scale, shift = (condition @ modulation).chunk(2, dim=-1)
        value = (field @ w_in) * (1 + scale[:, None, None]) + shift[:, None, None]
        return torch.nn.functional.gelu(value) @ w_out
