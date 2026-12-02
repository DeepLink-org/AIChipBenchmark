"""FullyConnectedTensorProductConv standalone KernelSwift-style benchmark.

Calls the cuEquivariance Torch operation with its fallback enabled where supported.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn
import cuequivariance as cue
import cuequivariance_torch as cuet

PROFILES = {'atoms-64': {'nodes': 64}, 'atoms-1024': {'nodes': 1024}}
DEFAULT_PROFILE = 'atoms-64'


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
    size = profile["nodes"]
    index = torch.arange(size)
    edges = torch.stack((torch.cat((index, index)), torch.cat((index.roll(1), index.roll(-1)))))
    edge_count = edges.shape[-1]
    direction = torch.nn.functional.normalize(torch.randn(edge_count, 3, generator=generator), dim=-1)
    harmonics = torch.cat((torch.ones(edge_count, 1), direction), dim=-1)
    return [torch.randn(size, 16, generator=generator), harmonics,
            torch.randn(edge_count, 8, generator=generator), edges]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        irreps = cue.Irreps("O3", "4x0e + 4x1o")
        harmonics = cue.Irreps("O3", "0e + 1o")
        self.operation = cuet.layers.FullyConnectedTensorProductConv(
            irreps, harmonics, irreps, batch_norm=False, mlp_channels=[8, 16],
            layout=cue.ir_mul, use_fallback=True)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        features, harmonics, embedding, edges = inputs
        size = features.shape[0]
        return self.operation(features, harmonics, embedding, (edges, (size, size)))
