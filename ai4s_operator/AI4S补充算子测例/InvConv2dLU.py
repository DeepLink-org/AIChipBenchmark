# Copyright (c) 2024 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Copyright 2020 Chengxi Zang

"""InvConv2dLU

Source: https://github.com/PaddlePaddle/PaddleScience/blob/c0c71321b334dc2c7aa37e56821b7aaf0a1889dd/ppsci/arch/moflow_basic.py#L164
Original MoFlow LU parameterization with permutation, signed log diagonal, pointwise convolution, and spatial log determinant.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'grid-16': {'n': 16}, 'grid-48': {'n': 48}}
DEFAULT_PROFILE = 'grid-16'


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
    n = profile["n"]
    return [torch.randn(3, 8, n, n, generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        q, _ = torch.linalg.qr(torch.randn(8, 8))
        p, l, u = torch.linalg.lu(q)
        diag = u.diagonal()
        self.register_buffer("p", p)
        self.register_buffer("sign", diag.sign())
        self.l = nn.Parameter(l.tril(-1))
        self.u = nn.Parameter(u.triu(1))
        self.log_diag = nn.Parameter(diag.abs().log())

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, = inputs
        eye = torch.eye(x.shape[1], device=x.device, dtype=x.dtype)
        weight = self.p @ (self.l.tril(-1) + eye) @ (self.u.triu(1) + torch.diag(self.sign * self.log_diag.exp()))
        out = torch.nn.functional.conv2d(x, weight[..., None, None])
        return out, x.shape[-2] * x.shape[-1] * self.log_diag.sum()
