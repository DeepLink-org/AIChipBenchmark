"""MeshGraphEdgeMLPConcat standalone KernelSwift-style benchmark.

Construct PhysicsNeMo mesh edge messages from concatenated edge, source and destination features.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'nodes-64': {'nodes': 64}, 'nodes-512': {'nodes': 512}}
DEFAULT_PROFILE = 'nodes-64'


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
    n = profile["nodes"]
    nodes = torch.randn(n, 8, generator=generator)
    dst = torch.arange(n).repeat_interleave(4)
    src = (dst + torch.tensor([1, 2, -1, -2]).repeat(n)) % n
    edges = torch.randn(len(src), 8, generator=generator)
    return [nodes, edges, src, dst]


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
            self.edge = nn.Sequential(mlp(24, 8), nn.LayerNorm(8))

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        nodes, edges, src, dst = inputs
        return self.edge(torch.cat((edges, nodes[src], nodes[dst]), dim=-1))
