# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""graph_coloring_assign

Source: https://github.com/NVIDIA/warp/blob/0a73885c6ed1cc8e4518c8eddb6ca06aeb27aa92/warp/_src/coloring.py
Catalog ref: ai4s_ops.xlsx · AI4S 算子第 679 行 (Warp, L3)
Parallel Jones-Plassmann priority graph coloring for conflict-free GPU Gauss-Seidel / XPBD physics constraints.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {
    "grid-64": {"side": 8, "rounds": 6},
    "grid-256": {"side": 16, "rounds": 8},
}
DEFAULT_PROFILE = "grid-64"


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
    n = side * side
    idx = torch.arange(n).reshape(side, side)
    # 4-connected + diagonal mesh edges (undirected)
    e1 = torch.stack((idx[:, :-1].flatten(), idx[:, 1:].flatten()), dim=-1)
    e2 = torch.stack((idx[:-1, :].flatten(), idx[1:, :].flatten()), dim=-1)
    e3 = torch.stack((idx[:-1, :-1].flatten(), idx[1:, 1:].flatten()), dim=-1)
    edges = torch.cat((e1, e2, e3), dim=0)
    edges = torch.cat((edges, edges.flip(-1)), dim=0)
    # Node priorities (floating weights for deterministic tie-free local maxima) + node states
    priorities = torch.rand(n, generator=generator) + torch.arange(n, dtype=torch.float32) * 1e-4
    node_weights = torch.randn(n, 4, generator=generator)
    return [priorities, node_weights, edges]


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        priorities, node_weights, edges = inputs
        n = priorities.shape[0]
        rounds = int(self.profile["rounds"])
        src, dst = edges.unbind(1)

        colors = torch.full((n,), -1, dtype=torch.int64, device=priorities.device)
        uncolored = torch.ones((n,), dtype=torch.bool, device=priorities.device)
        neg_inf = torch.full_like(priorities, -1e9)

        # Fixed-round Jones-Plassmann independent-set coloring
        for c in range(rounds):
            active_prio = torch.where(uncolored, priorities, neg_inf)
            edge_src_prio = active_prio[src]
            max_nbr = torch.full((n,), -1e9, dtype=priorities.dtype, device=priorities.device)
            max_nbr.scatter_reduce_(0, dst, edge_src_prio, reduce="amax", include_self=True)
            is_local_max = uncolored & (priorities > max_nbr)
            colors = torch.where(is_local_max, torch.full_like(colors, c), colors)
            uncolored = uncolored & (~is_local_max)

        # Assign fallback color index for any remaining nodes
        colors = torch.where(colors < 0, torch.full_like(colors, rounds), colors)
        # Aggregate node_weights per assigned color bucket (differentiable reduction verifying group layout)
        group_sums = node_weights.new_zeros((rounds + 1, node_weights.shape[-1]))
        group_sums = group_sums.index_add(0, colors, node_weights)
        return group_sums, colors.to(node_weights.dtype)
