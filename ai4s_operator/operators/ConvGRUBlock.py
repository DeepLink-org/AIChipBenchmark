"""ConvGRUBlock standalone KernelSwift-style benchmark.

One DLWP-style ConvGRU step over twelve HEALPix faces with a supplied prior state and pointwise convolutions.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'side-12': {'side': 12}, 'side-32': {'side': 32}}
DEFAULT_PROFILE = 'side-12'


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
    n = profile["side"]
    return [torch.randn(2, 12, 4, n, n, generator=generator) for _ in range(2)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.gates = nn.Conv2d(8, 8, 1)
            self.candidate = nn.Conv2d(8, 4, 1)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        field, previous = inputs
        b, faces, c, h, w = field.shape
        x = field.reshape(b*faces, c, h, w)
        hidden = previous.reshape_as(x)
        reset, update = self.gates(torch.cat((x, hidden), 1)).sigmoid().chunk(2, 1)
        candidate = self.candidate(torch.cat((x, reset * hidden), 1)).tanh()
        return ((1 - update) * hidden + update * candidate).reshape_as(field)
