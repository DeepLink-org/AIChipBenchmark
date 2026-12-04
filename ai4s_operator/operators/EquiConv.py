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

"""EquiConv

Implementation: https://github.com/mindspore-ai/mindscience/blob/f6ab11f24b2bea6d98626c20ca240857b31c9dad/MindChem/applications/deephe3nn/models/model.py#L99
Profile source: https://github.com/mindspore-ai/mindscience/blob/f6ab11f24b2bea6d98626c20ca240857b31c9dad/MindChem/applications/deephe3nn/configs/Bilayer_graphene_train.ini
First DeepHE3 node-edge tensor-product branch for the Bilayer Graphene configuration. Three 64x0e blocks provide the concatenated node-node-edge input. All six configured harmonic degrees are retained. Scalar multiplication is the component-normalized CG contraction for this scalar input. The operation includes the rank-one tensor-product weights, scalar gates and radial per-irrep weights. Graph edges and learned inputs are synthetic at the configured operator boundary.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'bilayer-first-equivariant': {'edges': 96, 'scalar_in': 192, 'basis': 128, 'channels': (64, 32, 16, 8, 8, 4)}}
DEFAULT_PROFILE = 'bilayer-first-equivariant'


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
    values=torch.randn(p['edges'],p['scalar_in'],generator=generator)
    harmonics=tuple(torch.randn(p['edges'],2*l+1,generator=generator) for l in range(len(p['channels'])))
    return [values,torch.rand(p['edges'],p['basis'],generator=generator),*harmonics]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        p=self.profile
        channels=p['channels']
        path_widths=(sum(channels),*channels[1:])
        first_scale=p['scalar_in']**0.5
        self.matrices=nn.ParameterList(nn.Parameter(torch.randn(p['scalar_in'],width)/first_scale) for width in path_widths)
        self.factors=nn.ParameterList(nn.Parameter(torch.randn(width)) for width in path_widths)
        self.radial=nn.Sequential(nn.Linear(p['basis'],64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,sum(channels)))
        z=torch.randn(1_000_000,generator=torch.Generator().manual_seed(42))
        self.register_buffer('scalar_scale',z.tanh().square().mean().rsqrt())
        self.register_buffer('gate_scale',z.sigmoid().square().mean().rsqrt())

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        values,radial,*harmonics=inputs
        channels=self.profile['channels']
        raw=[(values @ matrix * factor).unsqueeze(-1)*harmonic.unsqueeze(1) for matrix,factor,harmonic in zip(self.matrices,self.factors,harmonics)]
        scalar,gates=raw[0].squeeze(-1).split((channels[0],sum(channels[1:])),dim=-1)
        scale=self.radial(radial).split(channels,dim=-1)
        gates=gates.sigmoid()*self.gate_scale
        result=[scalar.tanh()*self.scalar_scale*scale[0]]
        for l,gate in enumerate(gates.split(channels[1:],dim=-1),1):
            result.append((raw[l]*gate.unsqueeze(-1)*scale[l].unsqueeze(-1)).flatten(1))
        return torch.cat(result,dim=-1)
