"""
FourierLayer operator (PhysicsNeMo nn.module.fourier_layers).

Maps low-dimensional spatial/spatio-temporal coordinates into a high-dimensional
periodic Fourier feature space via sin(2*pi * x @ B) and cos(2*pi * x @ B) to
alleviate spectral bias in physics-informed neural networks (PINNs) and neural
operators.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn

PROFILES = {
    "pinn_3d_medium": {
        "batch_size": 32,
        "num_points": 2048,
        "in_features": 4,
        "num_frequencies": 64,
        "freq_scale": 2.0,
    },
    "pinn_3d_large": {
        "batch_size": 64,
        "num_points": 4096,
        "in_features": 4,
        "num_frequencies": 128,
        "freq_scale": 4.0,
    },
}

DEFAULT_PROFILE = "pinn_3d_medium"


def get_profile(profile_name: str | None = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {list(PROFILES)}")
    return dict(PROFILES[name])


def get_init_inputs(profile_name: str | None = None) -> list:
    cfg = get_profile(profile_name)
    return [cfg["in_features"], cfg["num_frequencies"], cfg["freq_scale"]]


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)
    coords = torch.randn(
        cfg["batch_size"],
        cfg["num_points"],
        cfg["in_features"],
        generator=gen,
        dtype=torch.float32,
    )
    return [coords]


class Model(nn.Module):
    def __init__(
        self,
        in_features: int = 4,
        num_frequencies: int = 64,
        freq_scale: float = 2.0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_frequencies = num_frequencies
        self.freq_scale = float(freq_scale)

        gen = torch.Generator(device="cpu").manual_seed(1234)
        freq_init = (
            torch.randn(in_features, num_frequencies, generator=gen, dtype=torch.float32)
            * self.freq_scale
        )
        self.frequencies = nn.Parameter(freq_init)
        self.phase = nn.Parameter(torch.zeros(num_frequencies, dtype=torch.float32))

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        two_pi = 2.0 * math.pi
        angles = two_pi * torch.matmul(coords, self.frequencies) + self.phase
        features = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return features.contiguous()
