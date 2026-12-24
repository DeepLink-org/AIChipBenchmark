"""
VersatileConvSE3 operator (MindScience MindSPONGE.rf_diffusion.se3_transformer).

Full multi-degree SE(3)-equivariant tensor field graph convolution coupling both
degree-0 (scalar) and degree-1 (3D vector) node representations across all four
equivariant paths (0->0, 0->1, 1->0, 1->1) with radial basis MLPs and per-degree
self-interactions.
"""

from __future__ import annotations

import torch
import torch.nn as nn

PROFILES = {
    "protein_medium": {
        "num_nodes": 128,
        "neighbors": 12,
        "c0": 32,
        "c1": 16,
        "num_rbf": 16,
    },
    "protein_large": {
        "num_nodes": 256,
        "neighbors": 16,
        "c0": 48,
        "c1": 24,
        "num_rbf": 24,
    },
}

DEFAULT_PROFILE = "protein_medium"


def get_profile(profile_name: str | None = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {list(PROFILES)}")
    return dict(PROFILES[name])


def get_init_inputs(profile_name: str | None = None) -> list:
    cfg = get_profile(profile_name)
    return [cfg["c0"], cfg["c1"], cfg["num_rbf"]]


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)

    n = cfg["num_nodes"]
    k = cfg["neighbors"]
    coords = torch.randn(n, 3, generator=gen, dtype=torch.float32) * 3.0
    dst = torch.arange(n, dtype=torch.int64).repeat_interleave(k)
    src = (dst + torch.arange(1, k + 1, dtype=torch.int64).repeat(n)) % n
    edge_vec = coords[src] - coords[dst]
    # Avoid zero-length edges
    edge_vec = edge_vec + 0.05 * torch.randn(edge_vec.shape, generator=gen, dtype=torch.float32)

    f0 = torch.randn(n, cfg["c0"], generator=gen, dtype=torch.float32)
    f1 = torch.randn(n, cfg["c1"], 3, generator=gen, dtype=torch.float32)
    return [f0, f1, edge_vec, src, dst]


class Model(nn.Module):
    def __init__(self, c0: int = 32, c1: int = 16, num_rbf: int = 16) -> None:
        super().__init__()
        self.c0 = c0
        self.c1 = c1
        self.num_rbf = num_rbf

        centers = torch.linspace(0.0, 10.0, num_rbf, dtype=torch.float32)
        self.register_buffer("rbf_centers", centers)
        self.register_buffer("eye3", torch.eye(3, dtype=torch.float32))

        hidden = 64
        self.radial_00 = nn.Sequential(
            nn.Linear(num_rbf, hidden), nn.SiLU(), nn.Linear(hidden, c0 * c0, bias=False)
        )
        self.radial_01 = nn.Sequential(
            nn.Linear(num_rbf, hidden), nn.SiLU(), nn.Linear(hidden, c1 * c0, bias=False)
        )
        self.radial_10 = nn.Sequential(
            nn.Linear(num_rbf, hidden), nn.SiLU(), nn.Linear(hidden, c0 * c1, bias=False)
        )
        self.radial_11 = nn.Sequential(
            nn.Linear(num_rbf, hidden), nn.SiLU(), nn.Linear(hidden, 3 * c1 * c1, bias=False)
        )

        self.self0 = nn.Linear(c0, c0)
        self.self1 = nn.Parameter(torch.randn(c1, c1, dtype=torch.float32) / (c1**0.5))

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(
        self,
        f0: torch.Tensor,
        f1: torch.Tensor,
        edge_vec: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_nodes = f0.shape[0]
        num_edges = edge_vec.shape[0]

        dist = torch.sqrt((edge_vec * edge_vec).sum(dim=-1, keepdim=True) + 1e-8)
        unit = edge_vec / dist  # (E, 3)

        diff = dist - self.rbf_centers.to(dtype=f0.dtype).unsqueeze(0)
        rbf = torch.exp(-0.5 * diff * diff)

        f0_src = f0[edge_src]  # (E, C0)
        f1_src = f1[edge_src]  # (E, C1, 3)

        # 0 -> 0 scalar path
        w00 = self.radial_00(rbf).view(num_edges, self.c0, self.c0)
        m00 = torch.einsum("eij,ej->ei", w00, f0_src)

        # 1 -> 0 vector-to-scalar invariant dot path
        dot_1 = (f1_src * unit.unsqueeze(1)).sum(dim=-1)  # (E, C1)
        w10 = self.radial_10(rbf).view(num_edges, self.c0, self.c1)
        m10 = torch.einsum("eij,ej->ei", w10, dot_1)

        # 0 -> 1 scalar-to-vector equivariant path
        w01 = self.radial_01(rbf).view(num_edges, self.c1, self.c0)
        s01 = torch.einsum("eij,ej->ei", w01, f0_src)
        m01 = s01.unsqueeze(-1) * unit.unsqueeze(1)  # (E, C1, 3)

        # 1 -> 1 full 3-basis SE(3) path: identity, cross-product, traceless quadrupole
        ux, uy, uz = unit[:, 0], unit[:, 1], unit[:, 2]
        zero = torch.zeros_like(ux)
        cross_mat = torch.stack(
            [zero, -uz, uy, uz, zero, -ux, -uy, ux, zero], dim=-1
        ).view(num_edges, 3, 3)
        eye = self.eye3.to(dtype=f0.dtype).unsqueeze(0).expand(num_edges, -1, -1)
        quad_mat = unit.unsqueeze(-1) * unit.unsqueeze(-2) - eye / 3.0

        b0 = f1_src  # (E, C1, 3)
        b1 = torch.einsum("eij,ecj->eci", cross_mat, f1_src)
        b2 = torch.einsum("eij,ecj->eci", quad_mat, f1_src)
        basis_feats = torch.stack([b0, b1, b2], dim=1)  # (E, 3, C1, 3)

        w11 = self.radial_11(rbf).view(num_edges, 3, self.c1, self.c1)
        m11 = torch.einsum("ekij,ekjm->eim", w11, basis_feats)

        out0 = f0.new_zeros((num_nodes, self.c0))
        out0.index_add_(0, edge_dst, m00 + m10)
        out0 = out0 + self.self0(f0)

        out1 = f1.new_zeros((num_nodes, self.c1, 3))
        out1.index_add_(0, edge_dst, m01 + m11)
        out1 = out1 + torch.einsum("ij,njm->nim", self.self1, f1)

        return out0.contiguous(), out1.contiguous()
