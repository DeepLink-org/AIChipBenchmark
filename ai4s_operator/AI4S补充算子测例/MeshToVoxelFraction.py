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
#
# Kernel layout:
# 1) Closed-mesh voxel classification kernel
# 2) Open-mesh winding-number voxel classification kernel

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

"""MeshToVoxelFraction

Source: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/physicsnemo/nn/functional/geometry/mesh_to_voxel_fraction/_warp_impl/_kernels.py#L30
Uses the original convex sphere-mesh profiles, Warp PCG samples and per-voxel Monte Carlo estimator. Point signs are evaluated by the convex triangle-face half-spaces.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'upstream-small': {'subdivisions': 2, 'grid': 64, 'samples': 16, 'seed': 0}, 'upstream-next': {'subdivisions': 3, 'grid': 96, 'samples': 32, 'seed': 1}}
DEFAULT_PROFILE = 'upstream-small'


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
    device = torch.device('cpu')
    subdivisions = profile['subdivisions']
    grid_n = profile['grid']
    n_rings = 4 * 2 ** subdivisions
    n_segments = 8 * 2 ** subdivisions
    phi = torch.linspace(0.0, torch.pi, n_rings + 2, device=device)[1:-1]
    theta = torch.linspace(0.0, 2.0 * torch.pi, n_segments + 1, device=device)[:-1]
    phi_g, theta_g = torch.meshgrid(phi, theta, indexing='ij')
    sin_phi = phi_g.sin()
    ring_points = torch.stack([sin_phi * theta_g.cos(), sin_phi * theta_g.sin(), phi_g.cos()], dim=-1).reshape(-1, 3)
    mesh_vertices = torch.cat([torch.tensor([[0.0, 0.0, 1.0]], device=device), ring_points, torch.tensor([[0.0, 0.0, -1.0]], device=device)]).to(torch.float32)
    south_idx = n_rings * n_segments + 1
    j = torch.arange(n_segments, device=device)
    j_next = (j + 1) % n_segments
    north_fan = torch.stack([torch.zeros_like(j), 1 + j, 1 + j_next], dim=1)
    r = torch.arange(n_rings - 1, device=device).unsqueeze(1)
    base = 1 + r * n_segments
    p00 = base + j
    p01 = base + j_next
    p10 = base + n_segments + j
    p11 = base + n_segments + j_next
    body_tris = torch.stack([torch.stack([p00, p10, p11], dim=-1), torch.stack([p00, p11, p01], dim=-1)], dim=2).reshape(-1, 3)
    last = south_idx - n_segments
    south_fan = torch.stack([last + j, torch.full_like(j, south_idx), last + j_next], dim=1)
    mesh_indices = torch.cat([north_fan, body_tris, south_fan]).to(torch.int32).contiguous()
    mesh_vertices = mesh_vertices.contiguous()
    bbox_min = mesh_vertices.min(dim=0).values
    bbox_max = mesh_vertices.max(dim=0).values
    extent_value = float((bbox_max - bbox_min).amax().detach().cpu().item())
    extent_value = extent_value if extent_value > 0.0 else 1.0
    padding = 0.1 * extent_value
    origin = (bbox_min - padding).to(torch.float32).contiguous()
    voxel_size = (extent_value + 2.0 * padding) / float(grid_n)
    return [mesh_vertices, mesh_indices, origin, voxel_size, (grid_n, grid_n, grid_n)]


def pcg(state):
    mask = 0xffff_ffff
    hashed = (state * 747796405 + 2891336453) & mask
    mixed = (((hashed >> ((hashed >> 28) + 4)) ^ hashed) * 277803737) & mask
    return (mixed >> 22) ^ mixed


def classify(points, normals, plane_distance, center, inner, outer):
    """Closed convex-mesh point classification, with inscribed/circumscribed-sphere bounds."""
    local = points - center
    distance = local.square().sum(dim=-1)
    inside = distance < inner
    unknown = ((distance >= inner) & (distance <= outer)).nonzero().flatten()
    for batch in unknown.split(2048):
        inside[batch] = (local[batch] @ normals.mT <= plane_distance).all(dim=-1)
    return inside


def overlap_cells(triangles, origin, voxel_size, grid):
    # Broad phase uses triangle AABBs, as Warp's source query does.
    bottom = triangles.amin(dim=1)
    top = triangles.amax(dim=1)
    start = ((bottom - origin) / voxel_size).floor().long() - 1
    stop = ((top - origin) / voxel_size).floor().long()
    local_range = torch.cartesian_prod(*(torch.arange(n + 1, device=origin.device) for n in (stop - start).amax(dim=0).tolist()))
    cells = start[:, None, :] + local_range
    low = origin + cells.to(origin.dtype) * voxel_size
    high = low + voxel_size
    dims = torch.tensor(grid, device=origin.device)
    valid = ((cells >= 0) & (cells < dims) & (low <= top[:, None, :]) & (high >= bottom[:, None, :])).all(dim=-1)
    x, y, z = cells[valid].unbind(dim=-1)
    return (x + grid[0] * (y + grid[1] * z)).unique()


def voxelize(vertices, indices, origin, voxel_size, grid, n_samples, seed):
    triangles = vertices[indices.long().view(-1, 3)]
    center = vertices.mean(dim=0)
    a, b, c = triangles.unbind(dim=1)
    normals = torch.nn.functional.normalize(torch.cross(b - a, c - a, dim=-1), dim=-1)
    plane_distances = ((a - center) * normals).sum(dim=-1)
    normals = normals * torch.where(plane_distances < 0, -1.0, 1.0).unsqueeze(-1)
    plane_distances = plane_distances.abs()
    inner = plane_distances.amin().square()
    outer = (vertices - center).square().sum(dim=-1).amax()
    n_x, n_y, n_z = grid
    ids = torch.arange(n_x * n_y * n_z, device=vertices.device)
    voxel_indices = torch.stack((ids % n_x, (ids // n_x) % n_y, ids // (n_x * n_y)), dim=-1)
    lower = origin + voxel_indices.to(vertices.dtype) * voxel_size
    center_points = (lower + (lower + voxel_size)) * 0.5
    result = classify(center_points, normals, plane_distances, center, inner, outer).to(vertices.dtype)
    chosen = overlap_cells(triangles, origin, voxel_size, grid)
    state = pcg(chosen + seed)
    draws = []
    for _ in range(3 * n_samples):
        state = pcg(state)
        draws.append((state >> 8).to(vertices.dtype) / 16777216)
    positions = lower[chosen, None, :] + torch.stack(draws, dim=-1).reshape(-1, n_samples, 3) * voxel_size
    sampled = classify(positions.flatten(0, 1), normals, plane_distances, center, inner, outer)
    result[chosen] = sampled.reshape(-1, n_samples).to(vertices.dtype).mean(dim=-1)
    return result.view(n_z, n_y, n_x)


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        return voxelize(*inputs, self.profile['samples'], self.profile['seed'])
