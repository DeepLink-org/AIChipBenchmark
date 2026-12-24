"""
array_scan operator (Warp array_scan).

Parallel inclusive and exclusive prefix-sum scan over batched physical arrays
used for CSR sparse row-pointer construction, stream compaction, and cumulative
conservation integrals.
"""

from __future__ import annotations

import torch
import torch.nn as nn

PROFILES = {
    "scan_medium": {
        "batch_size": 64,
        "length": 4096,
    },
    "scan_large": {
        "batch_size": 128,
        "length": 8192,
    },
}

DEFAULT_PROFILE = "scan_medium"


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
    # Mildly positive values avoid catastrophic cancellation in long FP32 prefix sums
    values = torch.rand(cfg["batch_size"], cfg["length"], generator=gen, dtype=torch.float32) * 0.5 + 0.1
    return [values]


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inclusive = torch.cumsum(values, dim=-1)
        zeros = values.new_zeros((values.shape[0], 1))
        exclusive = torch.cat([zeros, inclusive[:, :-1]], dim=-1)
        return inclusive.contiguous(), exclusive.contiguous()
