"""HybridMeshEdgeBlock standalone KernelSwift-style benchmark.

The two-relation residual graph computation of the hybrid mesh block.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'mesh-small': {'n': 48, 'edges': 180, 'width': 8}, 'mesh-expanded': {'n': 192, 'edges': 900, 'width': 16}}
DEFAULT_PROFILE = 'mesh-small'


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
    n, e, c = (profile[key] for key in ("n", "edges", "width"))
    node = torch.randn((n, c), generator=generator)
    mesh = torch.randn((e, c), generator=generator)
    world = torch.randn((e // 2, c), generator=generator)
    graph_mesh = torch.randint(n, (2, e), generator=generator)
    graph_world = torch.randint(n, (2, e // 2), generator=generator)
    w_mesh = torch.randn((3*c, c), generator=generator) / (3*c)**0.5
    w_world = torch.randn((3*c, c), generator=generator) / (3*c)**0.5
    w2_mesh = torch.randn((c, c), generator=generator) / c**0.5
    w2_world = torch.randn((c, c), generator=generator) / c**0.5
    return [mesh, world, node, graph_mesh, graph_world, w_mesh, w_world, w2_mesh, w2_world]


def accumulate(messages, dst, count):
    return messages.new_zeros(count, *messages.shape[1:]).index_add(0, dst, messages)


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        mesh, world, nodes, geom, remote, w_geom, w_remote, h_geom, h_remote = inputs
        geom_data = torch.cat((mesh, nodes[geom[0]], nodes[geom[1]]), dim=-1)
        remote_data = torch.cat((world, nodes[remote[0]], nodes[remote[1]]), dim=-1)
        return mesh + torch.nn.functional.silu(geom_data @ w_geom) @ h_geom, world + torch.nn.functional.silu(remote_data @ w_remote) @ h_remote, nodes
