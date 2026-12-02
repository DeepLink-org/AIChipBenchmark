"""EquiConv standalone KernelSwift-style benchmark.

Reduced DeepHE3 reference: direction-dependent vector coupling and radial channel weighting.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'mesh-small': {'n': 48, 'edges': 180, 'width': 8}, 'mesh-expanded': {'n': 192, 'edges': 900, 'width': 16}}
DEFAULT_PROFILE = 'mesh-small'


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
    e, c = profile["edges"], profile["width"]
    value = torch.randn((e, c, 3), generator=generator)
    direction = torch.nn.functional.normalize(torch.randn((e, 3), generator=generator), dim=-1)
    distance = 0.5 + torch.rand((e, 1), generator=generator)
    weights = torch.randn((6, c), generator=generator) / 6**0.5
    return [value, direction, distance, weights]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        value, direction, distance, weights = inputs
        centers = torch.linspace(0.5, 1.5, weights.shape[0], device=weights.device)
        radial = torch.exp(-8 * (distance - centers).square()) @ weights
        parallel = (value * direction[:, None]).sum(-1, keepdim=True) * direction[:, None]
        return (value + parallel) * radial[..., None]
