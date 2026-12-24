# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""tridiagonal_symmetric_eigenvalues_qr

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/fem/linalg.py
Catalog ref: ai4s_ops.xlsx · AI4S 算子第 906 行 (Warp, L3)
Batched symmetric tridiagonal QR iteration with Wilkinson shifts and Givens rotations for eigenvalues & eigenvectors.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {
    "cells-128-4x4": {"cells": 128, "dim": 4, "sweeps": 12},
    "cells-1024-6x6": {"cells": 1024, "dim": 6, "sweeps": 16},
}
DEFAULT_PROFILE = "cells-128-4x4"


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
    n, d = profile["cells"], profile["dim"]
    diag = torch.randn(n, d, generator=generator) + torch.linspace(1.0, float(d), d)
    off = torch.randn(n, d - 1, generator=generator) * 0.35
    return [diag, off]


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        diag, off = inputs
        n, d = diag.shape
        sweeps = int(self.profile["sweeps"])

        # Assemble tridiagonal symmetric matrix T
        t = torch.diag_embed(diag)
        idx = torch.arange(d - 1, device=diag.device)
        t[:, idx, idx + 1] = off
        t[:, idx + 1, idx] = off

        eye = torch.eye(d, dtype=diag.dtype, device=diag.device).unsqueeze(0)
        q_total = eye.expand(n, d, d).clone()

        # Fixed-sweep shifted QR iteration with Wilkinson shift
        for _ in range(sweeps):
            a_end = t[:, d - 2, d - 2]
            b_end = t[:, d - 1, d - 1]
            c_end = t[:, d - 2, d - 1]
            delta = 0.5 * (a_end - b_end)
            sign = torch.where(delta >= 0, 1.0, -1.0).to(diag.dtype)
            mu = b_end - sign * (c_end * c_end) / (delta.abs() + torch.sqrt(delta * delta + c_end * c_end + 1e-12))

            shifted = t - mu[:, None, None] * eye
            # Givens rotations along the subdiagonal of shifted tridiagonal matrix
            q_step = eye.expand(n, d, d).clone()
            r = shifted
            for i in range(d - 1):
                a_ii = r[:, i, i]
                b_ji = r[:, i + 1, i]
                hyp = torch.sqrt(a_ii * a_ii + b_ji * b_ji + 1e-12)
                cs = a_ii / hyp
                sn = b_ji / hyp
                # Apply Givens from left to rows (i, i+1) of R
                row_i = r[:, i, :].clone()
                row_j = r[:, i + 1, :].clone()
                r = r.clone()
                r[:, i, :] = cs[:, None] * row_i + sn[:, None] * row_j
                r[:, i + 1, :] = -sn[:, None] * row_i + cs[:, None] * row_j
                # Accumulate Q_step <- Q_step G^T (columns i, i+1)
                col_i = q_step[:, :, i].clone()
                col_j = q_step[:, :, i + 1].clone()
                q_step = q_step.clone()
                q_step[:, :, i] = cs[:, None] * col_i + sn[:, None] * col_j
                q_step[:, :, i + 1] = -sn[:, None] * col_i + cs[:, None] * col_j
            t = r @ q_step + mu[:, None, None] * eye
            q_total = q_total @ q_step

        eigenvalues = torch.diagonal(t, dim1=-2, dim2=-1).contiguous()
        return eigenvalues, q_total.contiguous()
