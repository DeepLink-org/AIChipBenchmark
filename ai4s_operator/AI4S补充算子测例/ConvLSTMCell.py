# Copyright (c) 2023 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ConvLSTMCell

Source: https://github.com/PaddlePaddle/PaddleScience/blob/c0c71321b334dc2c7aa37e56821b7aaf0a1889dd/ppsci/arch/phycrnet.py#L229
Original PhyCRNet four circular convolution pairs, gating and recurrent memory update.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'grid-16': {'size': 16, 'channels': 8}, 'grid-48': {'size': 48, 'channels': 16}}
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
    c, n = profile["channels"], profile["size"]
    return [torch.randn(2, c, n, n, generator=generator) for _ in range(3)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        c = self.profile["channels"]
        self.to_inputs = nn.ModuleList(nn.Conv2d(c, c, 3, padding=1, padding_mode="circular") for _ in range(4))
        self.to_previous = nn.ModuleList(nn.Conv2d(c, c, 3, padding=1, padding_mode="circular", bias=False) for _ in range(4))
        for projection, bias in zip(self.to_inputs, (0.0, 0.0, 0.0, 1.0)):
            nn.init.constant_(projection.bias, bias)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, state, memory = inputs
        read, forget, value, out = (first(x) + recurrent(state) for first, recurrent in zip(self.to_inputs, self.to_previous))
        updated_memory = forget.sigmoid() * memory + read.sigmoid() * value.tanh()
        return out.sigmoid() * updated_memory.tanh(), updated_memory
