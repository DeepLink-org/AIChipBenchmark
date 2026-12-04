# Copyright (c) 2021-2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.
#
# SPDX-FileCopyrightText: Copyright (c) 2021-2022 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: MIT

"""ConvSE3

Implementation: https://github.com/NVIDIA/DeepLearningExamples/blob/729963dd47e7c8bd462ad10bfac7a7b0b604e6dd/DGLPyTorch/DrugDiscovery/SE3Transformer/se3_transformer/model/layers/convolution.py#L122
Profile source: https://github.com/NVIDIA/DeepLearningExamples/blob/729963dd47e7c8bd462ad10bfac7a7b0b604e6dd/DGLPyTorch/DrugDiscovery/SE3Transformer/README.md#default-configuration
The NVIDIA SE(3)-Transformer pairwise TFN graph-convolution path for degree one to degree one. Uses the published width of 32 channels, the default radial MLP (two width-32 ReLU layers), three basis frequencies, destination sum and the optional degree-one self interaction. The fixture supplies generic 3D point geometry and the rotational scalar, antisymmetric and traceless basis tensors at the convolution boundary.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'degree1-official-width32': {'nodes': 24, 'neighbors': 6, 'channels': 32, 'frequencies': 3}}
DEFAULT_PROFILE = 'degree1-official-width32'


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
    n,count,c=p['nodes'],p['neighbors'],p['channels']
    points=torch.rand(n,3,generator=generator)
    dst=torch.arange(n).repeat_interleave(count)
    src=(dst+torch.arange(1,count+1).repeat(n))%n
    delta=points[src]-points[dst]
    radial=delta.norm(dim=-1,keepdim=True)
    unit=delta/radial
    identity=torch.eye(3).expand(unit.size(0),-1,-1)
    u,v,w=unit.unbind(-1)
    zero=torch.zeros_like(u)
    cross=torch.stack((zero,-w,v,w,zero,-u,-v,u,zero),dim=-1).reshape(-1,3,3)
    quad=unit[:,:,None]*unit[:,None,:]-identity/3
    basis=torch.stack((identity*3**-0.5,cross*2**-0.5,quad*(3/2)**0.5),dim=2)
    return [torch.randn(n,c,3,generator=generator),src,dst,radial,basis]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        c=self.profile['channels']
        self.radial=nn.Sequential(nn.Linear(1,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU(),nn.Linear(32,c*c*3,bias=False))
        self.self_kernel=nn.Parameter(torch.randn(c,c)/c**0.5)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        nodes,src,dst,radial,basis=inputs
        c=self.profile['channels']
        weights=self.radial(radial).reshape(-1,c,c*3)
        features=(nodes[src] @ basis.flatten(-2)).reshape(-1,c*3,3)
        messages=weights@features+self.self_kernel@nodes[dst]
        return torch.zeros_like(nodes).index_add(0,dst,messages)
