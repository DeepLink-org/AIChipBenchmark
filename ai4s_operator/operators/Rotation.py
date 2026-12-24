"""
Rotation operator (cuEquivariance.torch SO(3) Wigner-D equivariant rotation).

Constructs exact orthogonal SO(3) rotation matrices from axis-angle vectors via
Rodrigues' formula and exact real Wigner D^(l) matrices for l = 0, 1, 2 using
the orthonormal traceless-symmetric basis identity D^(2)_ij(R) = tr(E_i^T R E_j R^T),
then rotates batched multi-degree irreducible representations (l = 0, 1, 2).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn

PROFILES = {
    "irreps_medium": {
        "batch_size": 512,
        "channels": 64,
    },
    "irreps_large": {
        "batch_size": 2048,
        "channels": 128,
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

    irreps = torch.randn(cfg["batch_size"], cfg["channels"], 9, generator=gen, dtype=torch.float32)
    rot_vec = torch.randn(cfg["batch_size"], 3, generator=gen, dtype=torch.float32) * 0.8
    return [irreps, rot_vec]


def _make_l2_basis() -> torch.Tensor:
    """Five orthonormal symmetric traceless 3x3 basis matrices matching real Y_{2,m}."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt6 = 1.0 / math.sqrt(6.0)
    basis = torch.zeros(5, 3, 3, dtype=torch.float32)
    # m = -2: xy
    basis[0, 0, 1] = inv_sqrt2
    basis[0, 1, 0] = inv_sqrt2
    # m = -1: yz
    basis[1, 1, 2] = inv_sqrt2
    basis[1, 2, 1] = inv_sqrt2
    # m = 0: (2z^2 - x^2 - y^2) / sqrt(6)
    basis[2, 0, 0] = -inv_sqrt6
    basis[2, 1, 1] = -inv_sqrt6
    basis[2, 2, 2] = 2.0 * inv_sqrt6
    # m = +1: xz
    basis[3, 0, 2] = inv_sqrt2
    basis[3, 2, 0] = inv_sqrt2
    # m = +2: (x^2 - y^2) / sqrt(2)
    basis[4, 0, 0] = inv_sqrt2
    basis[4, 1, 1] = -inv_sqrt2
    return basis


class Model(nn.Module):
    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.channels = channels
        self.register_buffer("l2_basis", _make_l2_basis())
        self.register_buffer("eye3", torch.eye(3, dtype=torch.float32))
        self.scale = nn.Parameter(torch.ones(1, channels, 3, dtype=torch.float32))

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def _rodrigues(self, rot_vec: torch.Tensor) -> torch.Tensor:
        theta = torch.sqrt((rot_vec * rot_vec).sum(dim=-1, keepdim=True) + 1e-12)
        axis = rot_vec / theta
        ax = axis[:, 0]
        ay = axis[:, 1]
        az = axis[:, 2]
        zero = torch.zeros_like(ax)

        k_mat = torch.stack(
            [
                torch.stack([zero, -az, ay], dim=-1),
                torch.stack([az, zero, -ax], dim=-1),
                torch.stack([-ay, ax, zero], dim=-1),
            ],
            dim=-2,
        )
        sin_t = torch.sin(theta).unsqueeze(-1)
        one_minus_cos = (1.0 - torch.cos(theta)).unsqueeze(-1)
        eye = self.eye3.to(dtype=rot_vec.dtype).unsqueeze(0)
        return eye + sin_t * k_mat + one_minus_cos * torch.matmul(k_mat, k_mat)

    def forward(self, irreps: torch.Tensor, rot_vec: torch.Tensor) -> torch.Tensor:
        r_mat = self._rodrigues(rot_vec)  # (B, 3, 3)

        # Build exact 5x5 real Wigner D^(2)(R) = tr(E_i^T R E_j R^T)
        basis = self.l2_basis.to(dtype=irreps.dtype)  # (5, 3, 3)
        re = torch.einsum("bpq,kqr->bkpr", r_mat, basis)
        rert = torch.einsum("bkpr,bsr->bkps", re, r_mat)
        d2 = torch.einsum("ips,bjps->bij", basis, rert)  # (B, 5, 5)

        f0 = irreps[:, :, 0:1] * self.scale[:, :, 0:1]
        f1 = torch.einsum("bij,bcj->bci", r_mat, irreps[:, :, 1:4]) * self.scale[:, :, 1:2]
        f2 = torch.einsum("bij,bcj->bci", d2, irreps[:, :, 4:9]) * self.scale[:, :, 2:3]

        return torch.cat([f0, f1, f2], dim=-1).contiguous()
