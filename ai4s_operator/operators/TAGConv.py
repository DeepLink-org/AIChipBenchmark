# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

"""TAGConv

Implementation: https://github.com/mindspore-ai/mindscience/blob/f6ab11f24b2bea6d98626c20ca240857b31c9dad/MindEnergy/applications/PowerFlowNet/src/gnn_ops.py#L159
Profile source: https://github.com/mindspore-ai/mindscience/blob/f6ab11f24b2bea6d98626c20ca240857b31c9dad/MindEnergy/applications/PowerFlowNet/train.py#L400
PowerFlowNet symmetric GCN normalization and three-hop TAGConv for the official default 14-bus scenario. Topology comes from https://matpower.org/docs/ref/matpower5.0/case14.html. Unit edges and synthetic 4-channel bus features form a reproducible isolated layer fixture.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'case14-default-powerflownet': {'nodes': 14, 'input': 4, 'output': 4, 'hidden': 64, 'blocks': 3, 'hops': 3}}
DEFAULT_PROFILE = 'case14-default-powerflownet'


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
    graph = torch.tensor([(0, 1), (0, 4), (1, 0), (1, 2), (1, 3), (1, 4), (2, 1), (2, 3), (3, 1), (3, 2), (3, 4), (3, 6), (3, 8), (4, 0), (4, 1), (4, 3), (4, 5), (5, 4), (5, 10), (5, 11), (5, 12), (6, 3), (6, 7), (6, 8), (7, 6), (8, 3), (8, 6), (8, 9), (8, 13), (9, 8), (9, 10), (10, 5), (10, 9), (11, 5), (11, 12), (12, 5), (12, 11), (12, 13), (13, 8), (13, 12)], dtype=torch.long).T.contiguous()
    return [torch.randn(profile['nodes'], profile['input'], generator=generator), graph]


class TAGPath(nn.Module):
    def __init__(self, input_channels, output_channels, hops):
        super().__init__()
        self.transforms = nn.ModuleList(nn.Linear(input_channels, output_channels, bias=False) for _ in range(hops + 1))
        self.bias = nn.Parameter(torch.zeros(output_channels))

    def forward(self, node, graph):
        src, dst = graph
        counts = node.new_zeros(node.size(0)).index_add(0, dst, node.new_ones(dst.numel()))
        inv = torch.where(counts > 0, counts.clamp_min(1e-10).rsqrt(), 0)
        norms = inv[src] * inv[dst]
        result = self.transforms[0](node)
        for linear in self.transforms[1:]:
            node = torch.zeros_like(node).index_add(0, dst, node[src] * norms[:, None])
            result = result + linear(node)
        return result + self.bias


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        p = self.profile
        self.layer = TAGPath(p['input'],p['output'],p['hops'])

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        node, graph = inputs
        return self.layer(node,graph)
