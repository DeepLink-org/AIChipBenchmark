"""TransolverBlock standalone KernelSwift-style benchmark.

Calls the upstream Torch layer directly with synthetic inputs.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn
from physicsnemo.models.transolver.transolver import TransolverBlock

PROFILES = {'mesh-128': {'nodes': 128, 'channels': 32}, 'mesh-1024': {'nodes': 1024, 'channels': 64}}
DEFAULT_PROFILE = 'mesh-128'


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
    return [torch.randn(1, profile["nodes"], profile["channels"], generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        self.operation = TransolverBlock(num_heads=4, hidden_dim=self.profile["channels"],
                                                    dropout=0.0, slice_num=16, use_te=False)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        return self.operation(*inputs)
