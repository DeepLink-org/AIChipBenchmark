# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""householder_qr_decomposition

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/fem/linalg.py
Catalog ref: ai4s_ops.xlsx · AI4S 算子第 701 行 (Warp, L3)
Explicit batched Householder reflector QR decomposition of local FEM element matrices (A = Q R) in pure PyTorch.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {
    "cells-128-4x4": {"cells": 128, "dim": 4},
    "cells-2048-6x6": {"cells": 2048, "dim": 6},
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
    a = torch.randn(n, d, d, generator=generator) + 1.5 * torch.eye(d)
    return [a]


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        a, = inputs
        n, d, _ = a.shape
        r = a.clone()
        eye = torch.eye(d, dtype=a.dtype, device=a.device).unsqueeze(0).expand(n, d, d)
        q = eye.clone()

        for k in range(d - 1):
            x = r[:, k:, k]
            norm_x = torch.sqrt((x * x).sum(dim=-1, keepdim=True) + 1e-12)
            sign = torch.where(x[:, :1] >= 0, 1.0, -1.0).to(a.dtype)
            v_sub = x.clone()
            v_sub[:, :1] = v_sub[:, :1] + sign * norm_x
            v_norm_sq = (v_sub * v_sub).sum(dim=-1, keepdim=True).clamp_min(1e-12)
            beta = 2.0 / v_norm_sq

            # Apply H_k = I - beta * v v^T to R (from left) and Q (from right)
            v = torch.zeros(n, d, dtype=a.dtype, device=a.device)
            v[:, k:] = v_sub
            vt_r = torch.einsum("ni,nij->nj", v, r)
            r = r - (beta * v).unsqueeze(-1) * vt_r.unsqueeze(1)
            q_v = torch.einsum("nij,nj->ni", q, v)
            q = q - q_v.unsqueeze(-1) * (beta * v).unsqueeze(1)

        return q, r
