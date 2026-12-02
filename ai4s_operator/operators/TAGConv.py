"""TAGConv standalone KernelSwift-style benchmark.

Topology-adaptive power-grid convolution summing learned feature maps at multiple normalized graph hops.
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
    weight = torch.rand(len(src), generator=generator) + 0.5
    return [nodes, src, dst, weight, torch.randn(4, 8, 8, generator=generator) * 0.15]


def aggregate(values, destination, node_count):
    return values.new_zeros(node_count, values.shape[-1]).index_add(0, destination, values)


def mlp(in_channels, out_channels):
    return nn.Sequential(nn.Linear(in_channels, 16), nn.SiLU(), nn.Linear(16, out_channels))

def step(nodes, src, dst, weight):
    degree = nodes.new_zeros(len(nodes)).index_add(0, dst, weight).clamp_min(1e-5).rsqrt()
    scaled = weight * degree[src] * degree[dst]
    return aggregate(nodes[src] * scaled[:, None], dst, len(nodes))


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        nodes, src, dst, edge_weight, filters = inputs
        readout = nodes @ filters[0]
        for weight in filters[1:]:
            nodes = step(nodes, src, dst, edge_weight)
            readout = readout + nodes @ weight
        return readout
