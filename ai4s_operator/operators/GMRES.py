# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GMRES

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/optim/linear.py#L2383
COO sparse matrix-vector products and the source restarted GMRES with an Arnoldi basis and a QR least-squares update recurrence.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'grid-8': {'side': 8, 'velocity': 0.22}, 'grid-20': {'side': 20, 'velocity': 0.22}}
DEFAULT_PROFILE = 'grid-8'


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
    side = profile["side"]
    grid = torch.arange(side**2, dtype=torch.int32).reshape(side, side)
    center = grid.flatten()
    left, right = grid[:, :-1].flatten(), grid[:, 1:].flatten()
    top, bottom = grid[:-1].flatten(), grid[1:].flatten()
    rows = torch.cat((center, left, right, top, bottom))
    cols = torch.cat((center, right, left, bottom, top))
    drift = profile["velocity"]
    values = torch.cat([torch.full(ids.shape, value, dtype=torch.float64)
                        for ids, value in ((center, 4.1), (left, -1 + drift), (right, -1 - drift),
                                           (top, -1.), (bottom, -1.))])
    forcing = torch.randn(center.shape, generator=generator, dtype=torch.float64)
    return [rows, cols, values, forcing]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        rows, cols, values, forcing = inputs
        rows, cols = rows.long(), cols.long()
        solution = torch.zeros_like(forcing)
        tolerance = 1e-10 * forcing.norm()

        def multiply(vector):
            return vector.new_zeros(vector.shape).index_add(0, rows, values * vector[cols])

        for start in range(0, 1200, 31):
            residual = forcing - multiply(solution)
            beta = residual.norm()
            if beta <= tolerance:
                break
            basis = [residual / beta]
            columns = []
            width = min(31, 1200 - start, forcing.numel())
            for j in range(width):
                vector = multiply(basis[j])
                # Modified Gram-Schmidt Arnoldi iteration.
                entries = []
                for q in basis:
                    entry = q.dot(vector)
                    entries.append(entry)
                    vector = vector - entry * q
                length = vector.norm()
                entries.append(length)
                column = torch.stack(entries)
                columns.append(torch.nn.functional.pad(column, (0, width - j - 1)))
                if length <= torch.finfo(length.dtype).eps:
                    break
                basis.append(vector / length)
            hessenberg = torch.stack(columns, dim=-1)
            rhs = torch.cat((beta.reshape(1), forcing.new_zeros(width)))
            q, r = torch.linalg.qr(hessenberg, mode='reduced')
            update = torch.linalg.solve_triangular(r, (q.mT @ rhs).unsqueeze(-1), upper=True).squeeze(-1)
            solution = solution + torch.stack(basis[:len(columns)], dim=1) @ update
        return solution
