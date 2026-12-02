"""GeoConvOut standalone KernelSwift-style benchmark.

DoMINO geometry-output MLP subgraph with Fourier-expanded neighbor coordinates.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'grid-6': {'side': 6, 'k': 4}, 'grid-12': {'side': 12, 'k': 8}}
DEFAULT_PROFILE = 'grid-6'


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
    side, k = profile["side"], profile["k"]
    neighbors = torch.rand((2, side**3, k, 3), generator=generator) - 0.5
    weights1 = 0.16 * torch.randn((3*k*5, 20), generator=generator)
    weights2 = 0.22 * torch.randn((20, 8), generator=generator)
    return [neighbors, weights1, weights2]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        neighbors, w1, w2 = inputs
        flat = neighbors.flatten(2)
        phase = torch.pi * flat[..., None] * torch.tensor((1, 2), dtype=flat.dtype, device=flat.device)
        features = torch.cat((flat, phase.sin().flatten(2), phase.cos().flatten(2)), dim=-1)
        out = (torch.nn.functional.gelu(features @ w1) @ w2).tanh()
        d = self.profile["side"]
        return out.transpose(1, 2).reshape(neighbors.shape[0], out.shape[-1], d, d, d)
