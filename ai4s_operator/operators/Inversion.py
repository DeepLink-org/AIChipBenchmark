"""
Inversion operator (cuEquivariance.torch O(3) parity inversion).

Applies exact O(3) spatial parity inversion (r -> -r) to multi-degree,
multi-parity irreducible representation blocks (0e, 0o, 1o, 1e, 2e, 2o), flipping
odd-parity components (0o, 1o, 2o) by -1 while preserving even-parity components,
coupled with equivariant per-irrep channel linear mixing.
"""

from __future__ import annotations

import torch
import torch.nn as nn

PROFILES = {
    "irreps_medium": {
        "batch_size": 1024,
        "channels": 128,
    },
    "irreps_large": {
        "batch_size": 4096,
        "channels": 256,
    },
}

DEFAULT_PROFILE = "irreps_medium"


def get_profile(profile_name: str | None = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {list(PROFILES)}")
    return dict(PROFILES[name])


def get_init_inputs(profile_name: str | None = None) -> list:
    cfg = get_profile(profile_name)
    return [cfg["channels"]]


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)
    # 0e(1) + 0o(1) + 1o(3) + 1e(3) + 2e(5) + 2o(5) = 18 irrep components
    irreps = torch.randn(cfg["batch_size"], cfg["channels"], 18, generator=gen, dtype=torch.float32)
    # Parity selector: +1 (identity) or -1 (inversion) per batch sample
    invert_flag = torch.where(
        torch.rand(cfg["batch_size"], 1, 1, generator=gen, dtype=torch.float32) > 0.5,
        torch.ones(cfg["batch_size"], 1, 1, dtype=torch.float32),
        -torch.ones(cfg["batch_size"], 1, 1, dtype=torch.float32),
    )
    return [irreps, invert_flag]


class Model(nn.Module):
    def __init__(self, channels: int = 128) -> None:
        super().__init__()
        self.channels = channels
        # Parity signs for [0e(1), 0o(1), 1o(3), 1e(3), 2e(5), 2o(5)]
        parity = torch.tensor(
            [1.0] * 1 + [-1.0] * 1 + [-1.0] * 3 + [1.0] * 3 + [1.0] * 5 + [-1.0] * 5,
            dtype=torch.float32,
        )
        self.register_buffer("parity_signs", parity)
        # Equivariant channel mixing weight per irrep block (6 blocks)
        self.block_weights = nn.Parameter(
            torch.randn(6, channels, channels, dtype=torch.float32) / (channels**0.5)
        )

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(self, irreps: torch.Tensor, invert_flag: torch.Tensor) -> torch.Tensor:
        signs = self.parity_signs.to(dtype=irreps.dtype).view(1, 1, 18)
        # Apply inversion where invert_flag < 0, keep identity where invert_flag > 0
        is_inv = 0.5 * (1.0 - invert_flag)
        effective_signs = (1.0 - is_inv) + is_inv * signs
        inverted = irreps * effective_signs

        slices = [(0, 1), (1, 2), (2, 5), (5, 8), (8, 13), (13, 18)]
        outs = []
        for idx, (s, e) in enumerate(slices):
            block = inverted[:, :, s:e]  # (B, C, m)
            mixed = torch.einsum("dc,bcm->bdm", self.block_weights[idx], block)
            outs.append(mixed)
        return torch.cat(outs, dim=-1).contiguous()
