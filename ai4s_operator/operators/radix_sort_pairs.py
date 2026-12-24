"""
radix_sort_pairs operator (Warp radix_sort_pairs).

Batched stable integer-key / floating-payload pair sorting used in spatial
hashing, Morton-code BVH construction, and particle cell-list reordering.
"""

from __future__ import annotations

import torch
import torch.nn as nn

PROFILES = {
    "particles_medium": {
        "batch_size": 16,
        "num_items": 8192,
        "value_dim": 4,
    },
    "particles_large": {
        "batch_size": 32,
        "num_items": 16384,
        "value_dim": 4,
    },
}

DEFAULT_PROFILE = "particles_medium"


def get_profile(profile_name: str | None = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {list(PROFILES)}")
    return dict(PROFILES[name])


def get_init_inputs(profile_name: str | None = None) -> list:
    return []


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)

    keys = torch.randint(
        0, 1 << 20, (cfg["batch_size"], cfg["num_items"]), generator=gen, dtype=torch.int64
    )
    values = torch.randn(
        cfg["batch_size"], cfg["num_items"], cfg["value_dim"], generator=gen, dtype=torch.float32
    )
    return [keys, values]


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sorted_keys, perm = torch.sort(keys, dim=-1, stable=True)
        gather_idx = perm.unsqueeze(-1).expand(-1, -1, values.shape[-1])
        sorted_values = torch.gather(values, dim=1, index=gather_idx)
        return sorted_values.contiguous(), sorted_keys.contiguous()
