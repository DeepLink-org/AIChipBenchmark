"""HybridMeshGraphNetProcessor

Implementation: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/physicsnemo/models/meshgraphnet/hybrid_meshgraphnet.py#L326
Profile source: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/test/models/meshgraphnet/test_hybrid_meshgraphnet.py#L44
Uses the official 20-node, 10-mesh-edge and 10-world-edge test at the 128-channel processor input boundary. Keeps separate edge updates and the source joint destination sum.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-mesh-and-world': {'nodes': 20, 'mesh_edges': 10, 'world_edges': 10, 'hidden': 128, 'blocks': 15}}
DEFAULT_PROFILE = 'official-mesh-and-world'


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
    n, m, w, c = (profile[key] for key in ('nodes', 'mesh_edges', 'world_edges', 'hidden'))
    mesh = torch.randint(n, (2, m), generator=generator)
    world = torch.randint(n, (2, w), generator=generator)
    return [torch.randn(n, c, generator=generator), torch.randn(m, c, generator=generator),
            torch.randn(w, c, generator=generator), mesh, world]


def mlp(inputs, width):
    return nn.Sequential(nn.Linear(inputs, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                         nn.Linear(width, width), nn.LayerNorm(width))


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        c = self.profile['hidden']
        n = self.profile['blocks']
        self.mesh = nn.ModuleList(mlp(3*c, c) for _ in range(n))
        self.world = nn.ModuleList(mlp(3*c, c) for _ in range(n))
        self.node = nn.ModuleList(mlp(2*c, c) for _ in range(n))

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        node, mesh, world, m_edges, w_edges = inputs
        for mesh_mlp, world_mlp, node_mlp in zip(self.mesh, self.world, self.node):
            mesh = mesh + mesh_mlp(torch.cat((mesh, node[m_edges[0]], node[m_edges[1]]), dim=-1))
            world = world + world_mlp(torch.cat((world, node[w_edges[0]], node[w_edges[1]]), dim=-1))
            edge = torch.cat((mesh, world), dim=0)
            destination = torch.cat((m_edges[1], w_edges[1]), dim=0)
            messages = node.new_zeros(node.shape).index_add(0, destination, edge)
            node = node + node_mlp(torch.cat((messages, node), dim=-1))
        return node
