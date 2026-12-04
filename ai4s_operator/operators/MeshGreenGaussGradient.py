# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MeshGreenGaussGradient

Source: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/physicsnemo/nn/functional/derivatives/mesh_green_gauss_gradient/mesh_green_gauss_gradient.py#L28
PhysicsNeMo's torch simplex Green–Gauss flux and face interpolation. Volumes use Torch's determinant.
"""

from __future__ import annotations

import torch
from torch import nn
import math

PROFILES = {'grid-10': {'size': 10}, 'grid-26': {'size': 26}}
DEFAULT_PROFILE = 'grid-10'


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
    n = profile["size"]
    g = torch.arange(n, dtype=torch.float32) / (n-1)
    points = torch.stack(torch.meshgrid(g, g, indexing="ij"), dim=-1).reshape(-1, 2)
    idx = torch.arange(n*n).reshape(n,n)
    a, b, c, d = (s.flatten() for s in (idx[:-1, :-1], idx[1:, :-1], idx[:-1, 1:], idx[1:, 1:]))
    cells = torch.cat((torch.stack((a, b, c), -1), torch.stack((b, d, c), -1)))
    neighbors = build_neighbors(cells)
    centers = points[cells].mean(1)
    return [points, cells, neighbors, centers[:, :1].sin() + centers[:, 1:]].copy()


def validate_inputs(
    points: torch.Tensor,
    cells: torch.Tensor,
    neighbors: torch.Tensor,
    values: torch.Tensor,
) -> None:
    """Validate mesh, adjacency, and value tensors for Green-Gauss reconstruction."""
    ### Validate mesh point coordinates and supported spatial dimensionality.
    if points.ndim != 2:
        raise ValueError(
            f"points must have shape (n_points, dims), got points.shape={points.shape}"
        )
    if points.shape[1] not in (2, 3):
        raise ValueError(
            f"mesh_green_gauss_gradient supports dims in {{2, 3}}, got {points.shape[1]}"
        )
    if not torch.is_floating_point(points):
        raise TypeError("points must be a floating-point tensor")

    ### Validate simplicial connectivity and compatibility with spatial dims.
    if cells.ndim != 2:
        raise ValueError(
            f"cells must have shape (n_cells, n_vertices), got cells.shape={cells.shape}"
        )
    expected_vertices = points.shape[1] + 1
    if cells.shape[1] != expected_vertices:
        raise ValueError(
            f"cells must contain {expected_vertices} vertices per simplex for dims={points.shape[1]}, "
            f"got {cells.shape[1]}"
        )
    if cells.dtype not in (torch.int32, torch.int64):
        raise TypeError("cells must be int32 or int64")

    ### Validate precomputed cell-neighbor tensor.
    if neighbors.ndim != 2:
        raise ValueError(
            "neighbors must have shape (n_cells, n_faces), "
            f"got neighbors.shape={neighbors.shape}"
        )
    n_cells = cells.shape[0]
    n_faces = cells.shape[1]
    if neighbors.shape != (n_cells, n_faces):
        raise ValueError(
            "neighbors shape must match (n_cells, n_faces): "
            f"expected ({n_cells}, {n_faces}), got {tuple(neighbors.shape)}"
        )
    if neighbors.dtype not in (torch.int32, torch.int64):
        raise TypeError("neighbors must be int32 or int64")

    ### Validate cell-centered values tensor.
    if values.ndim < 1:
        raise ValueError(
            f"values must have shape (n_cells, ...), got values.shape={values.shape}"
        )
    if values.shape[0] != n_cells:
        raise ValueError(
            f"values leading dimension must match n_cells: {values.shape[0]} != {n_cells}"
        )
    if not torch.is_floating_point(values):
        raise TypeError("values must be a floating-point tensor")

    ### Validate co-located tensors and index range invariants.
    if (
        points.device != cells.device
        or points.device != neighbors.device
        or points.device != values.device
    ):
        raise ValueError(
            "points, cells, neighbors, and values must be on the same device"
        )
    if cells.numel() > 0:
        idx_min = int(cells.min().item())
        idx_max = int(cells.max().item())
        if idx_min < 0 or idx_max >= points.shape[0]:
            raise ValueError(
                f"cells indices must satisfy 0 <= index < n_points ({points.shape[0]})"
            )
    if neighbors.numel() > 0:
        neigh_min = int(neighbors.min().item())
        neigh_max = int(neighbors.max().item())
        if neigh_min < -1 or neigh_max >= n_cells:
            raise ValueError(
                "neighbors entries must satisfy -1 <= index < n_cells "
                f"({n_cells}); got [{neigh_min}, {neigh_max}]"
            )


def build_neighbors(cells: torch.Tensor) -> torch.Tensor:
    """Build simplicial face-neighbor adjacency as ``(n_cells, n_faces)``.

    Face ``f`` corresponds to the simplex face opposite local vertex ``f``.
    Boundary faces are marked with ``-1``.
    """
    if cells.ndim != 2:
        raise ValueError(
            f"cells must have shape (n_cells, n_vertices), got {cells.shape=}"
        )
    if cells.dtype not in (torch.int32, torch.int64):
        raise TypeError("cells must be int32 or int64")

    n_cells, n_vertices = cells.shape
    neighbors = torch.full(
        (n_cells, n_vertices), -1, device=cells.device, dtype=torch.int64
    )

    open_faces: dict[tuple[int, ...], tuple[int, int]] = {}
    cells_cpu = cells.to(dtype=torch.int64).detach().cpu().tolist()

    for cell_idx, cell in enumerate(cells_cpu):
        for face_idx in range(n_vertices):
            face_verts = tuple(int(cell[v]) for v in range(n_vertices) if v != face_idx)
            key = tuple(sorted(face_verts))
            if key in open_faces:
                other_cell, other_face = open_faces.pop(key)
                neighbors[cell_idx, face_idx] = other_cell
                neighbors[other_cell, other_face] = cell_idx
            else:
                open_faces[key] = (cell_idx, face_idx)

    return neighbors

def mesh_green_gauss_gradient_torch(
    points: torch.Tensor,
    cells: torch.Tensor,
    neighbors: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    """Compute Green-Gauss cell gradients with eager PyTorch tensor ops."""
    ### Validate mesh/value tensors and geometry compatibility.
    validate_inputs(points=points, cells=cells, neighbors=neighbors, values=values)

    n_cells = cells.shape[0]
    dims = points.shape[1]
    n_faces = cells.shape[1]
    value_shape = values.shape[1:]
    values_flat = values.reshape(n_cells, -1)
    n_components = values_flat.shape[1]

    cells_i64 = cells.to(dtype=torch.int64)
    neighbors_i64 = neighbors.to(dtype=torch.int64)

    cell_points = points[cells_i64]
    centroids = cell_points.mean(dim=1)

    # Simplex volume |det(E)| / d!, with E the edge vectors from vertex 0
    edges = cell_points[:, 1:] - cell_points[:, :1]  # (n_cells, dims, dims)
    cell_volume = torch.linalg.det(edges).abs() / math.factorial(dims)
    cell_volume = torch.clamp(cell_volume, min=1.0e-12)

    grad_flat = torch.zeros(
        (n_cells, dims, n_components),
        device=values.device,
        dtype=values.dtype,
    )

    ### Accumulate Green-Gauss face fluxes into per-cell gradients.
    for face_idx in range(n_faces):
        face_local = [idx for idx in range(n_faces) if idx != face_idx]
        verts = cell_points[:, face_local, :]

        if dims == 2:
            va = verts[:, 0]
            vb = verts[:, 1]
            edge = vb - va
            normal = torch.stack((edge[:, 1], -edge[:, 0]), dim=-1)
            face_center = 0.5 * (va + vb)
        else:
            va = verts[:, 0]
            vb = verts[:, 1]
            vc = verts[:, 2]
            normal = 0.5 * torch.cross(vb - va, vc - va, dim=-1)
            face_center = (va + vb + vc) / 3.0

        to_face = face_center - centroids
        sign = torch.where(
            torch.einsum("bi,bi->b", normal, to_face) >= 0.0,
            1.0,
            -1.0,
        ).unsqueeze(-1)
        coeff = (sign * normal) / cell_volume.unsqueeze(-1)
        coeff = coeff.to(dtype=values.dtype)

        neigh = neighbors_i64[:, face_idx]
        face_values = values_flat
        interior = neigh >= 0
        if torch.any(interior):
            face_values = values_flat.clone()
            face_values[interior] = 0.5 * (
                values_flat[interior] + values_flat[neigh[interior]]
            )

        grad_flat = grad_flat + coeff.unsqueeze(-1) * face_values.unsqueeze(1)

    ### Restore gradient output layout.
    return grad_flat.reshape(n_cells, dims, *value_shape)


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        return mesh_green_gauss_gradient_torch(*inputs)
