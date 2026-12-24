# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MarchingCubes

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/render/render_opengl.py
Catalog ref: ai4s_ops.xlsx · AI4S 算子第 478 行 (Warp, L2)
Vectorized 3D Marching Cubes voxel sign-cube classification and 12-edge isosurface vertex interpolation in pure PyTorch.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {
    "grid-16": {"dim": 16, "iso": 0.0},
    "grid-32": {"dim": 32, "iso": 0.0},
}
DEFAULT_PROFILE = "grid-16"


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
    d = profile["dim"]
    axis = torch.linspace(-1.2, 1.2, d)
    gx, gy, gz = torch.meshgrid(axis, axis, axis, indexing="ij")
    # Smooth metaball-perturbed sphere SDF field
    sdf = torch.sqrt(gx * gx + gy * gy + gz * gz + 1e-6) - 0.75
    sdf = sdf + 0.08 * torch.randn(d, d, d, generator=generator)
    return [sdf]


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        # 8 cube corners in local coordinates (dx, dy, dz)
        corners = torch.tensor(
            [
                [0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 1, 1],
            ],
            dtype=torch.int64,
        )
        # Standard 12 cube edges (corner_a, corner_b)
        edges = torch.tensor(
            [
                [0, 1], [1, 2], [2, 3], [3, 0],
                [4, 5], [5, 6], [6, 7], [7, 4],
                [0, 4], [1, 5], [2, 6], [3, 7],
            ],
            dtype=torch.int64,
        )
        self.register_buffer("corners", corners)
        self.register_buffer("edges", edges)
        self._corner_offsets = (
            (0, 0, 0),
            (1, 0, 0),
            (1, 1, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (1, 1, 1),
            (0, 1, 1),
        )

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        sdf, = inputs
        iso = float(self.profile["iso"])
        d = sdf.shape[0]
        # Gather 8 corner values for all (d-1)^3 cells: shape (C, 8)
        c_vals = torch.stack(
            [
                sdf[cx : d - 1 + cx, cy : d - 1 + cy, cz : d - 1 + cz]
                for cx, cy, cz in self._corner_offsets
            ],
            dim=-1,
        ).reshape(-1, 8)

        # Edge endpoints values (C, 12)
        va = c_vals[:, self.edges[:, 0]]
        vb = c_vals[:, self.edges[:, 1]]
        crossing = ((va < iso) ^ (vb < iso))

        # Safe linear interpolation factor t = (iso - va) / (vb - va)
        denom = vb - va
        safe_denom = torch.where(denom.abs() > 1e-6, denom, torch.ones_like(denom))
        t = ((iso - va) / safe_denom).clamp(0.0, 1.0)

        # World coordinates of voxel origins
        coords = torch.arange(d - 1, device=sdf.device, dtype=sdf.dtype)
        ox, oy, oz = torch.meshgrid(coords, coords, coords, indexing="ij")
        origin = torch.stack((ox, oy, oz), dim=-1).reshape(-1, 1, 3)

        corners_f = self.corners.to(dtype=sdf.dtype)
        pa = origin + corners_f[self.edges[:, 0]][None, :, :]
        pb = origin + corners_f[self.edges[:, 1]][None, :, :]
        # Interpolated isosurface edge vertices (C, 12, 3), masked to zero on inactive edges
        mask_f = crossing.to(dtype=sdf.dtype)
        vertices = (pa + t[..., None] * (pb - pa)) * mask_f[..., None]
        # Per-cell cube bitmask encoded as float plus mean active vertex position
        return vertices, mask_f
