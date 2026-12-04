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

"""PDENet

Implementation: https://github.com/mindspore-ai/mindscience/blob/f6ab11f24b2bea6d98626c20ca240857b31c9dad/mindscience/models/neural_operator/pdenet.py#L145
Profile source: https://github.com/mindspore-ai/mindscience/blob/f6ab11f24b2bea6d98626c20ca240857b31c9dad/mindscience/models/neural_operator/pdenet.py#L77
Periodic moment-constrained PDE-Net single Euler step. Uses the documented 16x16 grid, 5x5 kernels and third-order moments. The moment kernels of the pinned implementation accept one input channel, so the fixture exercises the supported scalar-field branch. The learned coefficient fields and unconstrained moments are deterministic synthetic inputs.
"""

from __future__ import annotations

import torch
from torch import nn
import math
from torch.nn import functional as F

PROFILES = {'doc-grid16-scalar-moments': {'size': 16, 'kernel': 5, 'order': 3, 'dx': 2.0, 'dy': 0.01, 'dt': 0.01}}
DEFAULT_PROFILE = 'doc-grid16-scalar-moments'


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
    terms=(p['order']+1)*(p['order']+2)//2
    return [torch.rand(1,1,p['size'],p['size'],generator=generator),torch.rand(terms-1,p['size'],p['size'],generator=generator),torch.randn(terms,p['kernel'],p['kernel'],generator=generator)*0.01]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        p=self.profile
        k,order=p['kernel'],p['order']
        offsets=torch.arange(k,dtype=torch.float64)-k//2
        mom_matrix=torch.stack([offsets.pow(i)/math.factorial(i) for i in range(k)])
        inv=torch.linalg.inv(mom_matrix).float()
        freqs=[(d-j,j) for d in range(order+1) for j in range(d+1)]
        raw=torch.zeros(len(freqs),k,k)
        mask=torch.ones_like(raw)
        scale=torch.ones(len(freqs),1,1)
        row=torch.arange(k)
        for i,(x_order,y_order) in enumerate(freqs):
            raw[i,y_order,x_order]=1
            mask[i][row[:,None]+row[None,:] <= x_order+y_order]=0
            scale[i]=1/(p['dx']**x_order*p['dy']**y_order)
        self.register_buffer('inverse_moment',inv)
        self.register_buffer('raw',raw)
        self.register_buffer('mask',mask)
        self.register_buffer('scale',scale)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, coefficient, moment = inputs
        full_moment = self.raw + self.mask * moment
        kernel=(self.inverse_moment @ full_moment @ self.inverse_moment.T)*self.scale
        padding=self.profile['kernel']//2
        result=F.conv2d(F.pad(x,(padding,)*4,mode='circular'),kernel[:,None])
        return result[:,:1]+self.profile['dt']*(result[:,1:]*coefficient).sum(dim=1,keepdim=True)
