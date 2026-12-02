"""Mesh_Reduced standalone KernelSwift-style benchmark.

Mesh prediction through node encoding, latent pooling, global conditioning and full-mesh decoding.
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
            self.edge = nn.ModuleList(mlp(24, 8) for _ in range(3))
            self.node = nn.ModuleList(mlp(16, 8) for _ in range(3))
            self.encode = mlp(8, 8)
            self.evolve = mlp(8, 8)
            self.decode = mlp(16, 3)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        nodes, edges, src, dst = inputs
        nodes = self.encode(nodes)
        for edge_mlp, node_mlp in zip(self.edge, self.node):
            edges = edges + edge_mlp(torch.cat((edges, nodes[src], nodes[dst]), -1))
            received = aggregate(edges, dst, len(nodes)) / 4
            nodes = nodes + node_mlp(torch.cat((nodes, received), -1))
        pool = nodes.reshape(-1, 4, 8).mean(1)
        latent = self.evolve(pool + pool.mean(0))
        return self.decode(torch.cat((nodes, latent.repeat_interleave(4, 0)), -1))
