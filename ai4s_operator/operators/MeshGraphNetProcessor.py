"""MeshGraphNetProcessor

Implementation: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/physicsnemo/models/meshgraphnet/meshgraphnet.py#L276
Profile source: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/test/models/meshgraphnet/test_meshgraphnet.py#L42
Uses the official two 20-node, 10-edge graphs at the 128-channel processor input boundary with 15 residual edge/node updates. Encoder and decoder are outside this processor benchmark.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-2x20nodes': {'graphs': 2, 'nodes': 20, 'edges': 10, 'hidden': 128, 'blocks': 15}}
DEFAULT_PROFILE = 'official-2x20nodes'


def get_profile(profile_name=None):
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[name])
    except KeyError:
        raise ValueError(f"unknown profile {name!r}; choose from {tuple(PROFILES)}") from None


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    b, n, m, c = (profile[key] for key in ('graphs', 'nodes', 'edges', 'hidden'))
    offset = n * torch.arange(b).unsqueeze(-1)
    src = (torch.randint(n, (b, m), generator=generator) + offset).flatten()
    dst = (torch.randint(n, (b, m), generator=generator) + offset).flatten()
    return [torch.randn(b*n, c, generator=generator), torch.randn(b*m, c, generator=generator), src, dst]


def mlp(inputs, width):
    return nn.Sequential(nn.Linear(inputs, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                         nn.Linear(width, width), nn.LayerNorm(width))


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        c = self.profile['hidden']
        self.edges = nn.ModuleList(mlp(3 * c, c) for _ in range(self.profile['blocks']))
        self.nodes = nn.ModuleList(mlp(2 * c, c) for _ in range(self.profile['blocks']))

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        node, edge, src, dst = inputs
        for edge_model, node_model in zip(self.edges, self.nodes):
            edge = edge + edge_model(torch.cat((edge, node[src], node[dst]), dim=-1))
            summed = node.new_zeros(node.shape).index_add(0, dst, edge)
            node = node + node_model(torch.cat((summed, node), dim=-1))
        return node
