# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""householder_make_hessenberg

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/fem/linalg.py
Catalog ref: ai4s_ops.xlsx · AI4S 算子第 700 行 (Warp, L3)
Explicit batched Householder similarity reduction of square matrices to upper Hessenberg form (H = Q^T A Q).
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {
    "cells-128-5x5": {"cells": 128, "dim": 5},
    "cells-2048-6x6": {"cells": 2048, "dim": 6},
}
DEFAULT_PROFILE = "cells-128-5x5"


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
    x = torch.randn(n, d, d, generator=generator)
    # Symmetric positive definite + mild skew perturbation for realistic conditioning
    a = 0.5 * (x + x.transpose(-1, -2)) + 0.1 * x + 2.0 * torch.eye(d)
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
        h = a.clone()
        q = torch.eye(d, dtype=a.dtype, device=a.device).unsqueeze(0).expand(n, d, d).clone()

        for k in range(d - 2):
            x = h[:, k + 1 :, k]
            norm_x = torch.sqrt((x * x).sum(dim=-1, keepdim=True) + 1e-12)
            sign = torch.where(x[:, :1] >= 0, 1.0, -1.0).to(a.dtype)
            v_sub = x.clone()
            v_sub[:, :1] = v_sub[:, :1] + sign * norm_x
            beta = 2.0 / (v_sub * v_sub).sum(dim=-1, keepdim=True).clamp_min(1e-12)

            v = torch.zeros(n, d, dtype=a.dtype, device=a.device)
            v[:, k + 1 :] = v_sub
            # Left multiply H <- (I - beta v v^T) H
            vt_h = torch.einsum("ni,nij->nj", v, h)
            h = h - (beta * v).unsqueeze(-1) * vt_h.unsqueeze(1)
            # Right multiply H <- H (I - beta v v^T)
            h_v = torch.einsum("nij,nj->ni", h, v)
            h = h - h_v.unsqueeze(-1) * (beta * v).unsqueeze(1)
            # Accumulate orthogonal similarity matrix Q <- Q (I - beta v v^T)
            q_v = torch.einsum("nij,nj->ni", q, v)
            q = q - q_v.unsqueeze(-1) * (beta * v).unsqueeze(1)

        return h, q
