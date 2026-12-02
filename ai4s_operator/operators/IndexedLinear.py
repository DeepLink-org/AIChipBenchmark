"""IndexedLinear standalone KernelSwift-style benchmark.

Grouped indexed linear map, applying the same learned scalar coefficients across each vector component.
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
    n, c = profile["n"], profile["width"]
    x = torch.randn((n, c, 3), generator=generator)
    classes = torch.arange(n) % 4
    weights = torch.randn((4, c, c), generator=generator) / c**0.5
    return [x, classes, weights]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        values, classes, weight_groups = inputs
        return torch.einsum("noi,niv->nov", weight_groups.index_select(0, classes), values)
