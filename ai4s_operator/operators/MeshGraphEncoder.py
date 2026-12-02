"""MeshGraphEncoder standalone KernelSwift-style benchmark.

Calls PhysicsNeMo GNN layer with a PyG graph on a rectangular neighbor mesh.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn
from torch_geometric.data import Data
from physicsnemo.nn.module.gnn_layers.mesh_graph_encoder import MeshGraphEncoder

PROFILES = {'grid-64': {'side': 8, 'width': 16}, 'grid-1024': {'side': 32, 'width': 32}}
DEFAULT_PROFILE = 'grid-64'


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
    side, channels = profile["side"], profile["width"]
    index = torch.arange(side * side).reshape(side, side)
    forward_edges = [torch.stack((index[:, :-1].flatten(), index[:, 1:].flatten()), -1),
                     torch.stack((index[:-1, :].flatten(), index[1:, :].flatten()), -1)]
    orthogonal = [torch.cat((edges, edges.flip(-1)), dim=0) for edges in forward_edges]
    x = torch.randn(side * side, channels, generator=generator)

    edges = torch.cat(orthogonal, dim=0).T.contiguous()
    return [x, edges, torch.randn(edges.shape[1], channels, generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        width = self.profile["width"]
        self.operation = MeshGraphEncoder("sum", width, width, width, width, width, width, width)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        nodes, edges, features = inputs
        graph = Data(edge_index=edges, num_nodes=nodes.shape[0])
        return self.operation(features, nodes, nodes.clone(), graph)
