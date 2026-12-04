# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""bsr_mv

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/sparse.py#L5401
Warp's non-transposed BSR matvec for alpha=1 and beta=0. Gather, multiply and accumulate by block row.
"""

import torch
from torch import nn


PROFILES = {'8-block-rows': {'rows': 8, 'block': 2}, '64-block-rows': {'rows': 64, 'block': 3}}
DEFAULT_PROFILE = '8-block-rows'


def get_profile(profile_name=None):
    profile_name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[profile_name])
    except KeyError as exc:
        raise ValueError(f"unknown profile {profile_name!r}; choose from {tuple(PROFILES)}") from exc


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    rows, block = profile["rows"], profile["block"]
    count = 3 * rows
    row = torch.randint(rows, (count,), generator=generator)
    column = torch.randint(rows, (count,), generator=generator)
    values = torch.randn(count, block, block, generator=generator)
    return [row, column, values, torch.randn(rows, block, generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        row, column, values, vector = inputs
        blocks = torch.bmm(values, vector[column, :, None]).squeeze(-1)
        return vector.new_zeros(vector.shape).index_add(0, row, blocks)
