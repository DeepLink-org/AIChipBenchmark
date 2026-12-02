"""GateActivation standalone KernelSwift-style benchmark.

SO(3) truncated-grid gated activation with scalar nonlinearity and m=0 imaginary constraint.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'lmax-2': {'degree': 2, 'c': 4}, 'lmax-4': {'degree': 4, 'c': 8}}
DEFAULT_PROFILE = 'lmax-2'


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
    d, c = profile["degree"], profile["c"]
    return [torch.randn((5, d+1, d+1, 2, c*(d+1)), generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        field, = inputs
        degree, c = self.profile["degree"], self.profile["c"]
        gates = field[:, 0, 0, 0, c:].reshape(field.shape[0], degree, c).sigmoid()
        features = field[..., :c]
        out = torch.cat((torch.nn.functional.silu(features[:, :1]), features[:, 1:] * gates[:, :, None, None]), dim=1)
        l = torch.arange(degree+1, device=field.device)
        m = l.clone()
        imag = torch.arange(2, device=field.device)
        valid = (m[None, :, None] <= l[:, None, None]) & ((m[:, None] != 0) | (imag[None, :] == 0))
        return out * valid[None, :, :, :, None]
