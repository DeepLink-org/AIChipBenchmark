"""PDENet standalone KernelSwift-style benchmark.

One periodic PDE-Net step using derivative moments and a learned pointwise nonlinear evolution law.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'grid-32': {'grid': 32}, 'grid-96': {'grid': 96}}
DEFAULT_PROFILE = 'grid-32'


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
    n = profile["grid"]
    xy = 2 * torch.pi * torch.arange(n) / n
    u = (xy.sin()[:, None] * xy.cos()[None, :]).unsqueeze(0).repeat(2, 1, 1)
    return [u, torch.randn(5, 1, generator=generator) * 0.02]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        u, coefficients = inputs
        h = 2 * torch.pi / self.profile["grid"]
        y0, y1 = u.roll(1, -2), u.roll(-1, -2)
        x0, x1 = u.roll(1, -1), u.roll(-1, -1)
        derivatives = torch.stack((u, (x1-x0)/(2*h), (y1-y0)/(2*h),
                                   (x0+x1-2*u)/h**2, (y0+y1-2*u)/h**2), dim=-1)
        return u + 0.02 * (torch.tanh(derivatives @ coefficients).squeeze(-1) + 0.1 * u.square())
