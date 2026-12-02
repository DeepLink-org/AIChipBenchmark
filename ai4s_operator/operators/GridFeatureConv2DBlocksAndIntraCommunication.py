"""GridFeatureConv2DBlocksAndIntraCommunication standalone KernelSwift-style benchmark.

FIGConv-style plane convolutions followed by communication through shared physical axes of the XY, XZ, and YZ grids.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'side-16': {'side': 16}, 'side-48': {'side': 48}}
DEFAULT_PROFILE = 'side-16'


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
    return [torch.randn(2, 6, n, n, generator=generator) for _ in range(3)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.conv = nn.ModuleList(nn.Conv2d(6, 6, 3, padding=1) for _ in range(3))

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        xy, xz, yz = [layer(x) for layer, x in zip(self.conv, inputs)]
        return (xy + xz.mean(-1, keepdim=True) + yz.mean(-1).unsqueeze(-2),
                xz + xy.mean(-1, keepdim=True) + yz.mean(-2, keepdim=True),
                yz + xy.mean(-2).unsqueeze(-1) + xz.mean(-2, keepdim=True))
