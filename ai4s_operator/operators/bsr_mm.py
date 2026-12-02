"""bsr_mm standalone KernelSwift-style benchmark.

Block-sparse matrix product with sparse block-pair accumulation. The reference examines a dense pair mask.
Profiles are synthetic workloads; they do not reproduce upstream performance.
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

    return [row, column, values, torch.randint(rows, (count,), generator=generator),
            torch.randint(rows, (count,), generator=generator),
            torch.randn(count, block, block, generator=generator)]


def pack(rows, columns, blocks, row_count, column_count):
    key, inverse = torch.unique(rows * column_count + columns, sorted=True, return_inverse=True)
    merged = blocks.new_zeros((key.numel(), *blocks.shape[1:])).index_add(0, inverse, blocks)
    row = torch.div(key, column_count, rounding_mode="floor")
    counts = torch.bincount(row, minlength=row_count)
    pointer = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    return pointer, key.remainder(column_count), merged


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        row_a, col_a, block_a, row_b, col_b, block_b = inputs
        left, right = (col_a[:, None] == row_b).nonzero(as_tuple=True)
        blocks = torch.bmm(block_a[left], block_b[right])
        return pack(row_a[left], col_b[right], blocks, self.profile["rows"], self.profile["rows"])
