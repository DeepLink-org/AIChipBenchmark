# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""bsr_axpy

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/sparse.py
Catalog ref: ai4s_ops.xlsx · AI4S 算子第 555 行 (Warp, L3)
Block-Sparse Row (BSR) matrix-matrix scaled addition Y = alpha * X + beta * Y with structural sparsity union.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {
    "rows-16-b3": {"rows": 16, "cols": 16, "block": 3, "nnz_x": 48, "nnz_y": 48},
    "rows-64-b3": {"rows": 64, "cols": 64, "block": 3, "nnz_x": 256, "nnz_y": 256},
}
DEFAULT_PROFILE = "rows-16-b3"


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
    rows, cols, block = profile["rows"], profile["cols"], profile["block"]
    nx, ny = profile["nnz_x"], profile["nnz_y"]

    # Deterministic unique block coordinates with ~50% structural overlap
    total = rows * cols
    perm_x = torch.randperm(total, generator=generator)[:nx]
    overlap = nx // 2
    perm_y = torch.cat((perm_x[:overlap], torch.randperm(total, generator=generator)[: ny - overlap]))
    rx, cx = perm_x // cols, perm_x % cols
    ry, cy = perm_y // cols, perm_y % cols

    val_x = torch.randn(nx, block, block, generator=generator)
    val_y = torch.randn(ny, block, block, generator=generator)
    alpha = torch.tensor(0.75)
    beta = torch.tensor(-0.35)
    return [rx, cx, val_x, ry, cy, val_y, alpha, beta]


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        rx, cx, val_x, ry, cy, val_y, alpha, beta = inputs
        rows = int(self.profile["rows"])
        cols = int(self.profile["cols"])
        block = int(self.profile["block"])

        # Map (row, col) block coordinates into flattened grid and accumulate alpha*X + beta*Y
        flat_x = rx * cols + cx
        flat_y = ry * cols + cy
        out = val_x.new_zeros((rows * cols, block, block))
        out = out.index_add(0, flat_x, alpha * val_x)
        out = out.index_add(0, flat_y, beta * val_y)
        return out.reshape(rows, cols, block, block)
