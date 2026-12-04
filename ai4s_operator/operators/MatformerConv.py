# Copyright 2024 Huawei Technologies Co., Ltd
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

"""MatformerConv

Implementation: https://github.com/mindspore-ai/mindscience/blob/f6ab11f24b2bea6d98626c20ca240857b31c9dad/MindChem/applications/matformer/models/transformer.py#L35
Profile source: https://github.com/mindspore-ai/mindscience/blob/f6ab11f24b2bea6d98626c20ca240857b31c9dad/MindChem/applications/matformer/config.yaml
Crystal graph attention of the published MindScience Matformer configuration (128 node and edge channels, four heads, concatenation, FP32). This is the evaluation branch. Padded edge and node masks remain part of the operation. The 64-vertex fixture is synthetic because dataset graphs are loaded externally.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

PROFILES = {'matformer-config-synthetic-graph': {'nodes': 64, 'neighbors': 8, 'channels': 128, 'heads': 4}}
DEFAULT_PROFILE = 'matformer-config-synthetic-graph'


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
    p=profile
    n,k,c=p['nodes'],p['neighbors'],p['channels']
    target=torch.arange(n).repeat_interleave(k)
    src=(target+torch.arange(1,k+1).repeat(n))%n
    mask=torch.ones(n,dtype=torch.bool)
    mask[-2:]=False
    edge_mask=mask[src]&mask[target]
    return [torch.randn(n,c,generator=generator), torch.stack((src,target)), torch.randn(n*k,c,generator=generator),mask,edge_mask]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        p=self.profile
        c,h=p['channels'],p['heads']
        self.query=nn.Linear(c,c*h)
        self.key=nn.Linear(c,c*h)
        self.value=nn.Linear(c,c*h)
        self.edge=nn.Linear(c,c*h,bias=False)
        self.concat=nn.Linear(c*h,c)
        self.skip=nn.Linear(c,c)
        self.msg_update=nn.Linear(3*c,3*c)
        self.msg_norm=nn.LayerNorm(3*c,eps=1e-5)
        self.alpha_norm=nn.LayerNorm(3*c,eps=1e-5)
        self.msg_out=nn.Sequential(nn.Linear(3*c,c),nn.LayerNorm(c,eps=1e-5))
        self.register_buffer('running_mean',torch.zeros(c))
        self.register_buffer('running_variance',torch.ones(c))
        self.gamma=nn.Parameter(torch.ones(c))
        self.beta=nn.Parameter(torch.zeros(c))

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        node, graph, edge, node_mask, edge_mask=inputs
        src,dst=graph
        h,c=self.profile['heads'],self.profile['channels']
        query=self.query(node).reshape(-1,h,c)
        key=self.key(node).reshape(-1,h,c)
        value=self.value(node).reshape(-1,h,c)
        edge=self.edge(edge).reshape(-1,h,c)
        q=query[dst]
        alpha=torch.cat((q*key[dst],q*key[src],q*edge),dim=-1)/(3*c)**0.5
        values=torch.cat((value[dst],value[src],edge),dim=-1)
        values=F.gelu(self.msg_norm(self.msg_update(values)),approximate='tanh')
        messages=self.msg_out(values*self.alpha_norm(alpha).sigmoid())
        summed=node.new_zeros(node.size(0),h,c).index_add(0,dst,messages*edge_mask[:,None,None])
        out=self.concat(summed.flatten(1))
        mask=node_mask[:,None]
        out=(out-self.running_mean)/(self.running_variance+1e-5).sqrt()
        return F.silu((out*self.gamma+self.beta)*mask)+self.skip(node)*mask
