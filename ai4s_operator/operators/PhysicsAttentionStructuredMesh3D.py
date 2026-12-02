"""PhysicsAttentionStructuredMesh3D standalone KernelSwift-style benchmark.

Calls the upstream Torch layer directly with synthetic inputs.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn
from physicsnemo.nn.module.physics_attention import PhysicsAttentionStructuredMesh3D

PROFILES = {'small-mesh': {'grid': (4, 4, 8), 'channels': 32}, 'expanded-mesh': {'grid': (8, 8, 16), 'channels': 64}}
DEFAULT_PROFILE = 'small-mesh'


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
    return [torch.randn(1, int(torch.tensor(profile["grid"]).prod()), profile["channels"], generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        channels = self.profile["channels"]
        self.operation = PhysicsAttentionStructuredMesh3D(channels, spatial_shape=self.profile["grid"], heads=4, dim_head=channels // 4,
                               slice_num=16, use_te=False)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        return self.operation(*inputs)
