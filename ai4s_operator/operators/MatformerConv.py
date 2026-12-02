"""MatformerConv standalone KernelSwift-style benchmark.

Crystal graph edge-gated attention subgraph, including endpoint and edge features.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn
import torch.nn.functional as F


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
    nodes = torch.randn((n, c), generator=generator)
    edges = torch.randn((e, c), generator=generator)
    topology = torch.randint(n, (2, e), generator=generator)
    qkv = torch.randn((3, c, c), generator=generator) / c**0.5
    msg = torch.randn((3*c, 3*c), generator=generator) / (3*c)**0.5
    proj = torch.randn((3*c, c), generator=generator) / (3*c)**0.5
    return [nodes, edges, topology, qkv, msg, proj]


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
        nodes, edges, topology, qkv, msg, proj = inputs
        src, dst = topology
        q, k, v = (nodes @ matrix for matrix in qkv)
        c = nodes.shape[-1]
        query = q[dst].repeat(1, 3)
        keys = torch.cat((k[dst], k[src], edges), dim=-1)
        gate = F.layer_norm(query * keys / (3*c)**0.5, (3*c,)).sigmoid()
        raw_message = torch.cat((v[dst], v[src], edges), dim=-1) @ msg
        messages = (F.gelu(F.layer_norm(raw_message, (3*c,))) * gate) @ proj
        out = accumulate(messages, dst, nodes.shape[0])
        return F.silu(F.layer_norm(out, (c,))) + nodes
