# Copyright (c) 2020 PaddlePaddle Authors. All Rights Reserved
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""GATConv

Source: https://github.com/PaddlePaddle/PGL/blob/6dbb47c4559352ea1b1e327ee0039c47095583af/pgl/nn/conv.py#L257
PGL multi-head graph attention with per-destination softmax, value weighting and edge aggregation.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'grid-64': {'side': 8, 'channels': 16, 'heads': 4}, 'grid-1024': {'side': 32, 'channels': 32, 'heads': 4}}
DEFAULT_PROFILE = 'grid-64'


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
    side, channels = profile["side"], profile["channels"]
    index = torch.arange(side * side).reshape(side, side)
    forward_edges = [torch.stack((index[:, :-1].flatten(), index[:, 1:].flatten()), -1),
                     torch.stack((index[:-1, :].flatten(), index[1:, :].flatten()), -1)]
    orthogonal = [torch.cat((edges, edges.flip(-1)), dim=0) for edges in forward_edges]
    x = torch.randn(side * side, channels, generator=generator)
    return [x, torch.cat(orthogonal, dim=0)]


def aggregate(messages, target, count):
    return messages.new_zeros((count, *messages.shape[1:])).index_add(0, target, messages)
def normalize_attention(scores, target, count):
    index = target[:, None].expand_as(scores)
    peak = scores.new_full((count, scores.shape[-1]), -torch.inf)
    peak.scatter_reduce_(0, index, scores.detach(), "amax")
    exp = (scores - peak[target]).exp()
    return exp / aggregate(exp, target, count)[target]


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        c, heads = self.profile["channels"], self.profile["heads"]
        self.linear = nn.Linear(c, c)
        self.weight_src = nn.Parameter(torch.empty(heads, c // heads))
        self.weight_dst = nn.Parameter(torch.empty(heads, c // heads))
        nn.init.xavier_uniform_(self.weight_src)
        nn.init.xavier_uniform_(self.weight_dst)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, edges = inputs
        src, dst = edges.unbind(1)
        value = self.linear(x).unflatten(-1, (self.profile["heads"], -1))
        scores = torch.nn.functional.leaky_relu((value * self.weight_src).sum(-1)[src] + (value * self.weight_dst).sum(-1)[dst], 0.2)
        alpha = normalize_attention(scores, dst, len(x))
        return aggregate(value[src] * alpha[..., None], dst, len(x)).flatten(1)
