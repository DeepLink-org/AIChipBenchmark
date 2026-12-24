"""
SO3Embedding operator (MindScience mindscience.e3nn.so2_conv.so3).

Constructs SO(3)-equivariant multi-degree (l = 0, 1, 2) spherical-harmonic node
embeddings from 3D interatomic edge vectors, Gaussian radial basis envelopes,
and scalar node features.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn

PROFILES = {
    "molecule_medium": {
        "num_nodes": 512,
        "num_edges": 4096,
        "in_channels": 32,
        "out_channels": 64,
        "num_rbf": 32,
        "cutoff": 5.0,
    },
    "molecule_large": {
        "num_nodes": 1024,
        "num_edges": 12288,
        "in_channels": 64,
        "out_channels": 96,
        "num_rbf": 64,
        "cutoff": 6.0,
    },
}

DEFAULT_PROFILE = "molecule_medium"


def get_profile(profile_name: str | None = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {list(PROFILES)}")
    return dict(PROFILES[name])


def get_init_inputs(profile_name: str | None = None) -> list:
    cfg = get_profile(profile_name)
    return [cfg["in_channels"], cfg["out_channels"], cfg["num_rbf"], cfg["cutoff"]]


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)

    node_feat = torch.randn(cfg["num_nodes"], cfg["in_channels"], generator=gen, dtype=torch.float32)
    # Random 3D edge displacements bounded within cutoff
    edge_dir = torch.randn(cfg["num_edges"], 3, generator=gen, dtype=torch.float32)
    edge_dir = edge_dir / edge_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    edge_len = (0.4 + 0.85 * torch.rand(cfg["num_edges"], 1, generator=gen, dtype=torch.float32)) * (
        cfg["cutoff"] * 0.9
    )
    edge_vec = edge_dir * edge_len

    edge_src = torch.randint(0, cfg["num_nodes"], (cfg["num_edges"],), generator=gen, dtype=torch.int64)
    edge_dst = torch.randint(0, cfg["num_nodes"], (cfg["num_edges"],), generator=gen, dtype=torch.int64)
    return [node_feat, edge_vec, edge_src, edge_dst]


def _real_spherical_harmonics_l2(unit_vec: torch.Tensor) -> torch.Tensor:
    """Compute real spherical harmonics Y_{l,m} for l = 0, 1, 2 (9 components)."""
    x = unit_vec[:, 0]
    y = unit_vec[:, 1]
    z = unit_vec[:, 2]

    c0 = 0.5 * math.sqrt(1.0 / math.pi)
    c1 = math.sqrt(3.0 / (4.0 * math.pi))
    c2_off = math.sqrt(15.0 / (4.0 * math.pi))
    c2_0 = math.sqrt(5.0 / (16.0 * math.pi))
    c2_2 = math.sqrt(15.0 / (16.0 * math.pi))

    y00 = torch.full_like(x, c0)
    y1m1 = c1 * y
    y10 = c1 * z
    y1p1 = c1 * x

    y2m2 = c2_off * (x * y)
    y2m1 = c2_off * (y * z)
    y20 = c2_0 * (3.0 * z * z - 1.0)
    y2p1 = c2_off * (x * z)
    y2p2 = c2_2 * (x * x - y * y)

    return torch.stack([y00, y1m1, y10, y1p1, y2m2, y2m1, y20, y2p1, y2p2], dim=-1)


class Model(nn.Module):
    def __init__(
        self,
        in_channels: int = 32,
        out_channels: int = 64,
        num_rbf: int = 32,
        cutoff: float = 5.0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_rbf = num_rbf
        self.cutoff = float(cutoff)

        centers = torch.linspace(0.0, self.cutoff, num_rbf, dtype=torch.float32)
        gamma = float(num_rbf / max(self.cutoff, 1e-3))
        self.register_buffer("rbf_centers", centers)
        self.gamma = gamma

        self.src_proj = nn.Linear(in_channels, out_channels)
        self.self_proj = nn.Linear(in_channels, out_channels)
        self.radial_fc1 = nn.Linear(num_rbf, out_channels)
        self.radial_act = nn.SiLU()
        self.radial_fc2 = nn.Linear(out_channels, 3 * out_channels)
        self.degree_scale = nn.Parameter(torch.ones(3, out_channels, dtype=torch.float32))

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(
        self,
        node_feat: torch.Tensor,
        edge_vec: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
    ) -> torch.Tensor:
        r = torch.sqrt((edge_vec * edge_vec).sum(dim=-1) + 1e-12)
        unit_vec = edge_vec / r.unsqueeze(-1)
        sh = _real_spherical_harmonics_l2(unit_vec)  # (E, 9)

        # Gaussian RBF with smooth cosine cutoff envelope
        diff = r.unsqueeze(-1) - self.rbf_centers.to(dtype=r.dtype)
        rbf = torch.exp(-self.gamma * diff * diff)
        u = (r / self.cutoff).clamp(0.0, 1.0)
        envelope = 0.5 * (torch.cos(math.pi * u) + 1.0)
        rbf = rbf * envelope.unsqueeze(-1)

        radial = self.radial_fc2(self.radial_act(self.radial_fc1(rbf)))
        radial = radial.view(-1, 3, self.out_channels) * self.degree_scale.unsqueeze(0)

        src_h = self.src_proj(node_feat)[edge_src]  # (E, C)
        w0 = (radial[:, 0, :] * src_h).unsqueeze(1)  # (E, 1, C)
        w1 = (radial[:, 1, :] * src_h).unsqueeze(1).expand(-1, 3, -1)
        w2 = (radial[:, 2, :] * src_h).unsqueeze(1).expand(-1, 5, -1)
        edge_weights = torch.cat([w0, w1, w2], dim=1)  # (E, 9, C)

        edge_emb = edge_weights * sh.unsqueeze(-1)  # (E, 9, C)

        num_nodes = node_feat.shape[0]
        node_emb = edge_emb.new_zeros((num_nodes, 9, self.out_channels))
        node_emb.index_add_(0, edge_dst, edge_emb)

        # Inject self scalar (l=0) embedding
        self_l0 = self.self_proj(node_feat).unsqueeze(1)
        zero_pad = self_l0.new_zeros((num_nodes, 8, self.out_channels))
        node_emb = node_emb + torch.cat([self_l0, zero_pad], dim=1)
        return node_emb.contiguous()
