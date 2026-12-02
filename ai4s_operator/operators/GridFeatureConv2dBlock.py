"""GridFeatureConv2dBlock standalone KernelSwift-style benchmark.

A factorized grid block with folded depth channels, two spatial convolutions, and a residual skip.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn
import torch.nn.functional as F


PROFILES = {'field-small': {'side': 20, 'depth': 3, 'width': 4}, 'field-expanded': {'side': 48, 'depth': 4, 'width': 8}}
DEFAULT_PROFILE = 'field-small'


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
    side, z, c = (profile[key] for key in ("side", "depth", "width"))
    field = torch.randn((2, c, z, side, side), generator=generator)
    weight = torch.randn((2, c*z, c*z, 3, 3), generator=generator) / (9*c*z)**0.5
    return [field, weight]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        field, weights = inputs
        packed = field.flatten(1, 2)
        hidden = F.conv2d(packed, weights[0], padding=1)
        hidden = F.gelu(F.group_norm(hidden, 1))
        update = F.group_norm(F.conv2d(hidden, weights[1], padding=1), 1)
        return F.gelu(update + packed).reshape_as(field)
