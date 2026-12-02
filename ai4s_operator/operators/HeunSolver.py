"""HeunSolver standalone KernelSwift-style benchmark.

One synthetic deterministic integration step for a linear ODE; compares the named method, without a trained denoising model.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn


PROFILES = {'vector-256': {'size': 256}, 'vector-8192': {'size': 8192}}
DEFAULT_PROFILE = 'vector-256'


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
    state = torch.randn(profile["size"], generator=generator)
    return [state, torch.tensor(0.05), torch.tensor(0.7)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        state, delta, rate = inputs
        slope = -rate * state
        predictor = state + delta * slope
        return state + 0.5 * delta * (slope - rate * predictor)
