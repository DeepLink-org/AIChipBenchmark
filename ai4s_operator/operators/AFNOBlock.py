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

"""AFNOBlock

Implementation: https://github.com/mindspore-ai/mindscience/blob/f6ab11f24b2bea6d98626c20ca240857b31c9dad/mindscience/models/neural_operator/afno2d.py#L108
Profile source: https://github.com/mindspore-ai/mindscience/blob/f6ab11f24b2bea6d98626c20ca240857b31c9dad/mindscience/models/neural_operator/afnonet.py#L68
Complete default MindScience AFNONet encoder block at the 16x32 post-patch grid with eight Fourier channel blocks. Uses PyTorch orthonormal rFFT for the original real DFT, retains h//2+1 modes on the width axis, applies split ReLU and soft shrinkage, and includes both residual paths and the MLP. The cross-device reference fixture uses FP32 and eval mode.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

PROFILES = {'afnonet-default-patch-grid': {'height': 16, 'width': 32, 'channels': 768, 'blocks': 8, 'mlp_ratio': 4}}
DEFAULT_PROFILE = 'afnonet-default-patch-grid'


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
    p = profile
    return [torch.randn(1,p['height']*p['width'],p['channels'],generator=generator)]


def mix(spectrum, weights, bias):
    matrix = torch.complex(weights[0], weights[1])
    return torch.einsum('bhwgi,gij->bhwgj',spectrum,matrix) + torch.complex(bias[0],bias[1])


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        p = self.profile
        c, blocks = p['channels'],p['blocks']
        block = c // blocks
        self.first_norm = nn.LayerNorm(c,eps=1e-6)
        self.last_norm = nn.LayerNorm(c,eps=1e-6)
        self.w1 = nn.Parameter(torch.randn(2,blocks,block,block)*0.02)
        self.w2 = nn.Parameter(torch.randn(2,blocks,block,block)*0.02)
        self.b1 = nn.Parameter(torch.randn(2,blocks,block)*0.02)
        self.b2 = nn.Parameter(torch.randn(2,blocks,block)*0.02)
        self.fc1 = nn.Linear(c,c*p['mlp_ratio'])
        self.fc2 = nn.Linear(c*p['mlp_ratio'],c)
        torch.nn.init.normal_(self.fc1.weight,std=0.02)
        torch.nn.init.normal_(self.fc2.weight,std=0.02)
        torch.nn.init.zeros_(self.fc1.bias)
        torch.nn.init.zeros_(self.fc2.bias)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, = inputs
        p = self.profile
        h,w,blocks = p['height'],p['width'],p['blocks']
        normed = self.first_norm(x)
        field = normed.reshape(x.size(0),h,w,-1)
        spectrum = torch.fft.rfftn(field,dim=(1,2),norm='ortho').unflatten(-1,(blocks,p['channels']//blocks))
        retained = min(h//2+1,spectrum.size(2))
        spectrum_cut = spectrum[:,:,:retained]
        a = mix(spectrum_cut,self.w1,self.b1)
        a = torch.complex(a.real.relu(),a.imag.relu())
        b = mix(a,self.w2,self.b2)
        b = torch.complex(F.softshrink(b.real,0.01),F.softshrink(b.imag,0.01))
        trailing = spectrum.new_zeros(spectrum.size(0),h,spectrum.size(2)-retained,blocks,spectrum.size(4))
        reassembled = torch.cat((b,trailing),dim=2).flatten(-2)
        filtered = torch.fft.irfftn(reassembled,s=(h,w),dim=(1,2),norm='ortho').reshape_as(x)
        y = x + normed + filtered
        return y + self.fc2(F.gelu(self.fc1(self.last_norm(y)),approximate='tanh'))
