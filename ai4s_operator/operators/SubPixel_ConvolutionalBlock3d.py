"""SubPixel_ConvolutionalBlock3d standalone KernelSwift-style benchmark.

Volumetric convolution followed by learned 2× height, width and depth subpixel reconstruction and PReLU.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'side-12': {'side': 12}, 'side-28': {'side': 28}}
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
    return [torch.randn(2, 6, n, n, n, generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.conv = nn.Conv3d(6, 48, 3, padding=1)
            self.activate = nn.PReLU()

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, = inputs
        b, c, d, h, w = x.shape
        v = self.conv(x).reshape(b, c, 2, 2, 2, d, h, w)
        v = v.permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(b, c, 2*d, 2*h, 2*w)
        return self.activate(v)
