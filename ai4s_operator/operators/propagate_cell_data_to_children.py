"""
propagate_cell_data_to_children operator (PhysicsNeMo mesh.subdivision._data).

Transfers coarse parent-cell physical field values onto refined child cells
during 1-to-4 triangle (or 1-to-8 tetrahedral) mesh subdivision using gradient-
reconstructed linear prolongation with conservative cell-average correction.
"""

from __future__ import annotations

import torch
import torch.nn as nn

PROFILES = {
    "subdiv_tri_medium": {
        "num_parents": 4096,
        "children_per_parent": 4,
        "num_fields": 16,
    },
    "subdiv_tet_large": {
        "num_parents": 8192,
        "children_per_parent": 8,
        "num_fields": 24,
    },
}

DEFAULT_PROFILE = "subdiv_tri_medium"


def get_profile(profile_name: str | None = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {list(PROFILES)}")
    return dict(PROFILES[name])


def get_init_inputs(profile_name: str | None = None) -> list:
    cfg = get_profile(profile_name)
    return [cfg["children_per_parent"]]


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)

    np_ = cfg["num_parents"]
    k = cfg["children_per_parent"]
    c = cfg["num_fields"]

    parent_data = torch.randn(np_, c, generator=gen, dtype=torch.float32)
    parent_grad = torch.randn(np_, c, 3, generator=gen, dtype=torch.float32) * 0.2
    parent_centroids = torch.randn(np_, 3, generator=gen, dtype=torch.float32)
    child_offsets = torch.randn(np_, k, 3, generator=gen, dtype=torch.float32) * 0.1
    child_centroids = (parent_centroids.unsqueeze(1) + child_offsets).reshape(np_ * k, 3)
    child_volumes = (0.8 + 0.4 * torch.rand(np_ * k, generator=gen, dtype=torch.float32)) / float(k)
    parent_idx = torch.arange(np_, dtype=torch.int64).repeat_interleave(k)
    return [parent_data, parent_grad, parent_centroids, child_centroids, child_volumes, parent_idx]


class Model(nn.Module):
    def __init__(self, children_per_parent: int = 4) -> None:
        super().__init__()
        self.children_per_parent = int(children_per_parent)

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(
        self,
        parent_data: torch.Tensor,
        parent_grad: torch.Tensor,
        parent_centroids: torch.Tensor,
        child_centroids: torch.Tensor,
        child_volumes: torch.Tensor,
        parent_idx: torch.Tensor,
    ) -> torch.Tensor:
        num_parents = parent_data.shape[0]
        num_fields = parent_data.shape[1]

        dx = child_centroids - parent_centroids[parent_idx]  # (N_c, 3)
        base = parent_data[parent_idx]  # (N_c, C)
        linear_corr = torch.einsum("ncd,nd->nc", parent_grad[parent_idx], dx)
        prolonged = base + linear_corr

        # Volume-weighted conservative mean correction so children preserve parent integral
        vol_sum = child_volumes.new_zeros((num_parents,))
        vol_sum.index_add_(0, parent_idx, child_volumes)
        w = child_volumes / vol_sum[parent_idx].clamp_min(1e-12)

        weighted_mean = parent_data.new_zeros((num_parents, num_fields))
        weighted_mean.index_add_(0, parent_idx, prolonged * w.unsqueeze(-1))

        residual = parent_data - weighted_mean
        conservative_child = prolonged + residual[parent_idx]
        return conservative_child.contiguous()
