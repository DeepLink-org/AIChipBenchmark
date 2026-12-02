"""BatchNorm standalone KernelSwift-style benchmark.

Original cuEquivariance instance-mode normalization of scalar and vector irreps.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn
import cuequivariance as cue
from cuequivariance_torch.layers import BatchNorm


PROFILES = {'atoms-48': {'n': 48, 'mul': 4}, 'atoms-192': {'n': 192, 'mul': 8}}
DEFAULT_PROFILE = 'atoms-48'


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
    return [torch.randn((2, profile["n"], 4*profile["mul"]), generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        m = self.profile["mul"]
        self.op = BatchNorm(cue.Irreps("O3", f"{m}x0e + {m}x1o"), layout=cue.mul_ir, instance=True)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        features, = inputs
        return self.op(features)
