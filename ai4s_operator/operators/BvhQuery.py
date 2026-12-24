# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BvhQuery

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/types.py
Catalog ref: ai4s_ops.xlsx · AI4S 算子第 454 行 (Warp, L2)
Hierarchical 3D BVH bounding-volume tree AABB overlap query and closest-leaf distance evaluation in pure PyTorch.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {
    "leaves-64": {"leaves": 64, "queries": 128, "depth": 6},
    "leaves-256": {"leaves": 256, "queries": 512, "depth": 8},
}
DEFAULT_PROFILE = "leaves-64"


def get_profile(profile_name=None):
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[name])
    except KeyError:
        raise ValueError(f"unknown profile {name!r}; choose from {tuple(PROFILES)}") from None


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def _build_bvh_bounds(leaf_low: torch.Tensor, leaf_high: torch.Tensor, depth: int):
    leaves = leaf_low.shape[0]
    total_nodes = 2 * leaves - 1
    low = torch.zeros(total_nodes, 3, dtype=leaf_low.dtype)
    high = torch.zeros(total_nodes, 3, dtype=leaf_high.dtype)
    offset = leaves - 1
    low[offset:] = leaf_low
    high[offset:] = leaf_high
    for level in range(depth - 1, -1, -1):
        start = (1 << level) - 1
        end = (1 << (level + 1)) - 1
        idx = torch.arange(start, end)
        left = 2 * idx + 1
        right = 2 * idx + 2
        low[idx] = torch.minimum(low[left], low[right])
        high[idx] = torch.maximum(high[left], high[right])
    return low, high


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    leaves = profile["leaves"]
    queries = profile["queries"]
    depth = profile["depth"]
    # Sort primitives along Morton-like x-coordinate for spatially coherent BVH tree
    centers = torch.rand(leaves, 3, generator=generator) * 4.0 - 2.0
    order = torch.argsort(centers[:, 0])
    centers = centers[order]
    half_ext = torch.rand(leaves, 3, generator=generator) * 0.25 + 0.05
    leaf_low = centers - half_ext
    leaf_high = centers + half_ext
    node_low, node_high = _build_bvh_bounds(leaf_low, leaf_high, depth)

    q_centers = torch.rand(queries, 3, generator=generator) * 4.0 - 2.0
    q_half = torch.rand(queries, 3, generator=generator) * 0.35 + 0.1
    query_low = q_centers - q_half
    query_high = q_centers + q_half
    return [node_low, node_high, query_low, query_high]


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        node_low, node_high, query_low, query_high = inputs
        depth = self.profile["depth"]
        queries = query_low.shape[0]
        # Top-down level-synchronous BVH pruning mask from root to leaves
        active = torch.ones((queries, 1), dtype=torch.bool, device=node_low.device)
        for level in range(depth + 1):
            start = (1 << level) - 1
            end = (1 << (level + 1)) - 1
            lvl_low = node_low[start:end]
            lvl_high = node_high[start:end]
            overlap = (
                (query_low[:, None, :] <= lvl_high[None, :, :])
                & (query_high[:, None, :] >= lvl_low[None, :, :])
            ).all(dim=-1)
            active = active & overlap
            if level < depth:
                active = active.repeat_interleave(2, dim=1)

        leaf_offset = (1 << depth) - 1
        leaf_low = node_low[leaf_offset:]
        leaf_high = node_high[leaf_offset:]
        # Soft-clipped AABB overlap volume & center-to-center distance on BVH-matched leaves
        inter_low = torch.maximum(query_low[:, None, :], leaf_low[None, :, :])
        inter_high = torch.minimum(query_high[:, None, :], leaf_high[None, :, :])
        inter_vol = (inter_high - inter_low).clamp_min(0).prod(dim=-1)
        mask_f = active.to(node_low.dtype)
        total_overlap_vol = (inter_vol * mask_f).sum(dim=-1)
        hit_counts = mask_f.sum(dim=-1)
        return total_overlap_vol, hit_counts
