"""
Conv operator (MindScience MindFlow.p2c2net PDE-constrained derivative conv).

Physics-constrained trainable finite-difference spatial-derivative convolution
from P2C2Net: enforces zero-sum stencil constraints (sum(w) = 0) and symmetric /
antisymmetric parity across learnable 2D finite-difference kernels with periodic
boundary padding to approximate first- and second-order PDE spatial derivatives.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

PROFILES = {
    "pde_grid_medium": {
        "batch_size": 16,
        "in_channels": 16,
        "out_channels": 32,
        "height": 64,
        "width": 64,
        "kernel_size": 5,
        "dx": 0.0625,
    },
    "pde_grid_large": {
        "batch_size": 32,
        "in_channels": 32,
        "out_channels": 64,
        "height": 128,
        "width": 128,
        "kernel_size": 5,
        "dx": 0.03125,
    },
}

DEFAULT_PROFILE = "pde_grid_medium"


def get_profile(profile_name: str | None = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {list(PROFILES)}")
    return dict(PROFILES[name])


def get_init_inputs(profile_name: str | None = None) -> list:
    cfg = get_profile(profile_name)
    return [cfg["in_channels"], cfg["out_channels"], cfg["kernel_size"], cfg["dx"]]


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)
    u = torch.randn(
        cfg["batch_size"],
        cfg["in_channels"],
        cfg["height"],
        cfg["width"],
        generator=gen,
        dtype=torch.float32,
    )
    return [u]


class Model(nn.Module):
    def __init__(
        self,
        in_channels: int = 16,
        out_channels: int = 32,
        kernel_size: int = 5,
        dx: float = 0.0625,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = int(kernel_size)
        self.pad = self.kernel_size // 2
        self.inv_dx = 1.0 / float(dx)
        self.inv_dx2 = self.inv_dx * self.inv_dx

        # Learnable raw kernels constrained in forward() to zero-sum PDE stencils
        scale = 0.1 / (in_channels * kernel_size * kernel_size) ** 0.5
        self.weight_grad = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size, dtype=torch.float32) * scale
        )
        self.weight_lap = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size, dtype=torch.float32) * scale
        )
        self.mix = nn.Parameter(torch.tensor([0.5, 0.5], dtype=torch.float32))

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        u_pad = F.pad(u, (self.pad, self.pad, self.pad, self.pad), mode="circular")

        # Antisymmetric zero-sum kernel (first-order advective derivative stencil)
        w1 = 0.5 * (self.weight_grad - self.weight_grad.flip(-2, -1))
        w1 = w1 - w1.mean(dim=(-2, -1), keepdim=True)

        # Symmetric zero-sum kernel (second-order diffusive/Laplacian stencil)
        w2 = 0.5 * (self.weight_lap + self.weight_lap.flip(-2, -1))
        w2 = w2 - w2.mean(dim=(-2, -1), keepdim=True)

        d1 = F.conv2d(u_pad, w1, bias=None, stride=1, padding=0) * (self.inv_dx * 0.1)
        d2 = F.conv2d(u_pad, w2, bias=None, stride=1, padding=0) * (self.inv_dx2 * 0.01)
        return (self.mix[0] * d1 + self.mix[1] * d2).contiguous()
