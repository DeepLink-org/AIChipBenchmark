"""SO3ConvolutionBlock standalone KernelSwift-style benchmark.

Calls the upstream Torch layer directly with synthetic inputs.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn
from physicsnemo.experimental.nn.symmetry.so3_block import SO3ConvolutionBlock

PROFILES = {'l2-128': {'batch': 128, 'channels': 8, 'order': 2}, 'l3-512': {'batch': 512, 'channels': 16, 'order': 3}}
DEFAULT_PROFILE = 'l2-128'


def get_profile(profile_name=None):
    profile_name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[profile_name])
    except KeyError as exc:
        raise ValueError(f"unknown profile {profile_name!r}; choose from {tuple(PROFILES)}") from exc


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    width = profile["order"] + 1
    return [torch.randn(profile["batch"], width, width, 2, profile["channels"], generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        channels, order = self.profile["channels"], self.profile["order"]
        self.operation = SO3ConvolutionBlock(channels, channels, order, order)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        return self.operation(*inputs)
