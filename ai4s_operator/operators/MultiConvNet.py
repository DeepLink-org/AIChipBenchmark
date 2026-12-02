"""MultiConvNet standalone KernelSwift-style benchmark.

PowerFlowNet-style parallel graph propagation using separate electrical edge channels.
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
    node_weights = torch.randn(3, 2, 8, 8, generator=generator) * 0.2
    return [nodes, src, dst, edges[:, :3].abs() + 0.2, node_weights]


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
        nodes, src, dst, edge_weight, node_weights = inputs
        for filters in node_weights:
            propagated = [step(nodes, src, dst, weight) for weight in edge_weight.unbind(-1)]
            branches = torch.stack(propagated).mean(0)
            nodes = torch.nn.functional.silu(nodes @ filters[0] + branches @ filters[1])
        return nodes
