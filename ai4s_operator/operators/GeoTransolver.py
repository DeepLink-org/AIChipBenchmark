"""GeoTransolver standalone KernelSwift-style benchmark.

Geometry-conditioned physics attention using learned slice assignment, slice-to-slice attention and mapping back to grid points.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'points-128': {'points': 128}, 'points-512': {'points': 512}}
DEFAULT_PROFILE = 'points-128'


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
    n = profile["points"]
    return [torch.rand(2, n, 3, generator=generator), torch.randn(2, n, 4, generator=generator)]


def aggregate(values, destination, node_count):
    return values.new_zeros(node_count, values.shape[-1]).index_add(0, destination, values)


def mlp(in_channels, out_channels):
    return nn.Sequential(nn.Linear(in_channels, 16), nn.SiLU(), nn.Linear(16, out_channels))


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.encode = mlp(7, 24)
            self.slice = nn.Linear(24, 12)
            self.attend = nn.MultiheadAttention(24, 4, batch_first=True)
            self.project = nn.Linear(24, 3)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        points, fields = inputs
        point_features = self.encode(torch.cat((points, fields), -1))
        assignment = self.slice(point_features).softmax(-1)
        latent = torch.einsum("bns,bnc->bsc", assignment, point_features) / assignment.sum(1)[..., None].clamp_min(1e-6)
        updated, _ = self.attend(latent, latent, latent, need_weights=False)
        return self.project(point_features + assignment @ updated)
