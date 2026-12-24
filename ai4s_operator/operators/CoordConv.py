"""
CoordConv operator (PaddleScience arch.dgmr).

Augments a 2D spatial field tensor (B, C, H, W) with normalized meshgrid
coordinates (x, y) in [-1, 1] and radial coordinate r = sqrt(x^2 + y^2) before
applying a 2D spatial convolution, injecting explicit positional awareness into
precipitation nowcasting and PDE surrogate models.
"""

from __future__ import annotations

import torch
import torch.nn as nn

PROFILES = {
    "radar_medium": {
        "batch_size": 8,
        "in_channels": 32,
        "out_channels": 64,
        "height": 64,
        "width": 64,
        "kernel_size": 3,
    },
    "radar_large": {
        "batch_size": 16,
        "in_channels": 64,
        "out_channels": 128,
        "height": 128,
        "width": 128,
        "kernel_size": 3,
    },
}

DEFAULT_PROFILE = "radar_medium"


def get_profile(profile_name: str | None = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {list(PROFILES)}")
    return dict(PROFILES[name])


def get_init_inputs(profile_name: str | None = None) -> list:
    cfg = get_profile(profile_name)
    return [cfg["in_channels"], cfg["out_channels"], cfg["kernel_size"]]


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)
    x = torch.randn(
        cfg["batch_size"],
        cfg["in_channels"],
        cfg["height"],
        cfg["width"],
        generator=gen,
        dtype=torch.float32,
    )
    return [x]


class Model(nn.Module):
    def __init__(
        self,
        in_channels: int = 32,
        out_channels: int = 64,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv2d(in_channels + 3, out_channels, kernel_size=kernel_size, padding=pad)

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, _, h, w = x.shape
        yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype)
        xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype)
        grid_y = yy.view(1, 1, h, 1).expand(bsz, 1, h, w)
        grid_x = xx.view(1, 1, 1, w).expand(bsz, 1, h, w)
        grid_r = torch.sqrt(grid_x * grid_x + grid_y * grid_y + 1e-12)
        aug = torch.cat([x, grid_x, grid_y, grid_r], dim=1)
        return self.conv(aug).contiguous()
