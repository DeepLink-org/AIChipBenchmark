# Copyright 2022 Huawei Technologies Co., Ltd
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

"""Convolution

Implementation: https://github.com/mindspore-ai/mindscience/blob/f6ab11f24b2bea6d98626c20ca240857b31c9dad/MindChem/applications/nequip/models/convolution.py#L32
Profile source: https://github.com/mindspore-ai/mindscience/blob/f6ab11f24b2bea6d98626c20ca240857b31c9dad/MindChem/applications/nequip/rmd.yaml
First RMD17 NequIP interaction, where upstream chemical embedding provides 64 even scalar channels, four species and spherical harmonics of degrees 0, 1, 2. For a scalar times a degree-l irrep, the normalized Clebsch–Gordan contraction is scalar multiplication in each component. The case includes the radial MLP, weighted edge messages, destination sum, linear readout and scalar self-connection before the subsequent gate. Uses synthetic graph fixtures at the official channel widths.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

PROFILES = {'rmd17-first-conv': {'nodes': 12, 'neighbors': 9, 'channels': 64, 'basis': 8, 'types': 4, 'lmax': 2}}
DEFAULT_PROFILE = 'rmd17-first-conv'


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
    dst=torch.arange(n).repeat_interleave(k)
    src=(dst+torch.arange(1,k+1).repeat(n))%n
    node=torch.randn(n,c,generator=generator)
    species=F.one_hot(torch.arange(n)%p['types'],p['types']).float()
    edge=tuple(torch.randn(n*k,2*l+1,generator=generator) for l in range(p['lmax']+1))
    return [node,species,src,dst,torch.rand(n*k,p['basis'],generator=generator),*edge]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        p=self.profile
        c=p['channels']
        self.pre=nn.Parameter(torch.randn(c,c)/c**0.5)
        self.radial=nn.ParameterList(nn.Parameter(torch.randn(i,o)/i**0.5) for i,o in ((p['basis'],c),(c,c),(c,c),(c,c*3)))
        self.after=nn.ParameterList(nn.Parameter(torch.randn(c,width)/c**0.5) for width in (3*c,c,c))
        self.skip=nn.Parameter(torch.randn(p['types'],c,3*c)/(p['types']*c)**0.5)
        values=torch.randn(1_000_000,generator=torch.Generator().manual_seed(42))
        self.register_buffer('activation_scale',F.silu(values).square().mean().rsqrt())

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        node,species,src,dst,radial,*edge=inputs
        projected=node@self.pre
        for weight in self.radial[:-1]:
            radial=F.silu(radial@weight)*self.activation_scale
        radial=(radial@self.radial[-1]).reshape(len(src),3,-1)
        outputs=[]
        for l,(harmonics,readout) in enumerate(zip(edge,self.after)):
            messages=(projected[src]*radial[:,l]).unsqueeze(-1)*harmonics.unsqueeze(1)
            out=node.new_zeros(len(node),projected.size(-1),harmonics.size(-1)).index_add(0,dst,messages)
            out=torch.einsum('nlm,lo->nom',out,readout)/self.profile['neighbors']**0.5
            outputs.append(out.flatten(1))
        outputs[0]=outputs[0]+torch.einsum('ns,nc,sco->no',species,node,self.skip)
        return torch.cat(outputs,dim=-1)
