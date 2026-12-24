# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HashGridQuery

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/types.py
Catalog ref: ai4s_ops.xlsx · AI4S 算子第 475 行 (Warp, L2)
3D spatial hash-grid 27-cell neighborhood query and SPH-style radial kernel neighbor aggregation in pure PyTorch.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {
    "particles-256": {"particles": 256, "table_size": 128, "bucket_cap": 8, "radius": 0.45},
    "particles-1024": {"particles": 1024, "table_size": 512, "bucket_cap": 8, "radius": 0.30},
}
DEFAULT_PROFILE = "particles-256"


def get_profile(profile_name=None):
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[name])
    except KeyError:
        raise ValueError(f"unknown profile {name!r}; choose from {tuple(PROFILES)}") from None


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def _hash_coords(coords: torch.Tensor, table_size: int) -> torch.Tensor:
    h = (coords[..., 0] * 73856093) ^ (coords[..., 1] * 19349663) ^ (coords[..., 2] * 83492791)
    return torch.remainder(h, table_size)


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    n = profile["particles"]
    table_size = profile["table_size"]
    cap = profile["bucket_cap"]
    radius = profile["radius"]

    positions = torch.rand(n, 3, generator=generator) * 2.0
    values = torch.randn(n, 4, generator=generator)
    cell_coords = torch.floor(positions / radius).to(torch.int64)
    cell_hash = _hash_coords(cell_coords, table_size)

    # Build deterministic fixed-capacity hash buckets (empty slots marked -1)
    buckets = torch.full((table_size, cap), -1, dtype=torch.int64)
    counts = torch.zeros(table_size, dtype=torch.int64)
    for pid in range(n):
        b = int(cell_hash[pid])
        slot = int(counts[b])
        if slot < cap:
            buckets[b, slot] = pid
            counts[b] = slot + 1
    return [positions, values, buckets]


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        offsets = torch.cartesian_prod(
            torch.tensor([-1, 0, 1], dtype=torch.int64),
            torch.tensor([-1, 0, 1], dtype=torch.int64),
            torch.tensor([-1, 0, 1], dtype=torch.int64),
        )
        self.register_buffer("neighbor_offsets", offsets)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        positions, values, buckets = inputs
        radius = float(self.profile["radius"])
        table_size = int(self.profile["table_size"])
        cell_coords = torch.floor(positions / radius).to(torch.int64)
        # Query all 27 neighboring hash cells per particle
        nbr_cells = cell_coords[:, None, :] + self.neighbor_offsets[None, :, :]
        nbr_hashes = _hash_coords(nbr_cells, table_size)
        cand_ids = buckets[nbr_hashes].flatten(1)  # (N, 27 * cap)
        valid = cand_ids >= 0
        safe_ids = cand_ids.clamp_min(0)

        diff = positions[:, None, :] - positions[safe_ids]
        dist_sq = (diff * diff).sum(dim=-1)
        dist = torch.sqrt(dist_sq + 1e-12)
        in_radius = valid & (dist < radius)
        # Poly6-like smooth radial weighting kernel (differentiable w.r.t. positions & values)
        q = (1.0 - dist / radius).clamp_min(0.0)
        weight = (q * q * q) * in_radius.to(positions.dtype)
        agg = (weight[..., None] * values[safe_ids]).sum(dim=1)
        norm = weight.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return agg / norm
