"""
diffusion operator (MindScience MindChem.diffcsp periodic crystal diffusion step).

Executes one periodic wrapped-normal reverse diffusion denoising step for
crystalline materials: evaluates periodic Fourier edge embeddings under minimum-
image fractional displacements, predicts wrapped-normal fractional coordinate
scores and symmetric lattice strain updates, and outputs updated lattice tensors
plus smooth circular periodic fractional state encodings.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn

PROFILES = {
    "crystal_medium": {
        "batch_size": 32,
        "num_atoms": 24,
        "hidden_dim": 64,
        "num_fourier": 8,
    },
    "crystal_large": {
        "batch_size": 64,
        "num_atoms": 32,
        "hidden_dim": 96,
        "num_fourier": 12,
    },
}

DEFAULT_PROFILE = "crystal_medium"


def get_profile(profile_name: str | None = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {list(PROFILES)}")
    return dict(PROFILES[name])


def get_init_inputs(profile_name: str | None = None) -> list:
    cfg = get_profile(profile_name)
    return [cfg["hidden_dim"], cfg["num_fourier"]]


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)

    bsz = cfg["batch_size"]
    nat = cfg["num_atoms"]
    hdim = cfg["hidden_dim"]

    frac_coords = torch.rand(bsz, nat, 3, generator=gen, dtype=torch.float32)
    eye = torch.eye(3, dtype=torch.float32).unsqueeze(0).expand(bsz, -1, -1)
    lattices = 4.5 * eye + 0.35 * torch.randn(bsz, 3, 3, generator=gen, dtype=torch.float32)
    atom_feats = torch.randn(bsz, nat, hdim, generator=gen, dtype=torch.float32)
    sigma_t = 0.05 + 0.35 * torch.rand(bsz, 1, 1, generator=gen, dtype=torch.float32)
    return [frac_coords, lattices, atom_feats, sigma_t]


class Model(nn.Module):
    def __init__(self, hidden_dim: int = 64, num_fourier: int = 8) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_fourier = num_fourier

        freqs = torch.arange(1, num_fourier + 1, dtype=torch.float32)
        self.register_buffer("freqs", freqs)

        # Pairwise message network: (h_i, h_j, lattice_gram(6), periodic_fourier(6*K))
        edge_in_dim = 2 * hidden_dim + 6 + 6 * num_fourier
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.coord_score_head = nn.Linear(hidden_dim, 3)
        self.lattice_score_head = nn.Linear(hidden_dim, 9)
        self.sigma_proj = nn.Linear(1, hidden_dim)

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(
        self,
        frac_coords: torch.Tensor,
        lattices: torch.Tensor,
        atom_feats: torch.Tensor,
        sigma_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, nat, _ = frac_coords.shape
        two_pi = 2.0 * math.pi

        # Periodic fractional displacements delta_f_ij = f_j - f_i
        df = frac_coords.unsqueeze(1) - frac_coords.unsqueeze(2)  # (B, N, N, 3)
        freqs = self.freqs.to(dtype=frac_coords.dtype)  # (K,)

        # Exact wrapped-normal damped periodic Fourier features
        angles = two_pi * df.unsqueeze(-1) * freqs.view(1, 1, 1, 1, -1)
        damp = torch.exp(
            -2.0 * (math.pi**2) * (sigma_t.view(bsz, 1, 1, 1, 1) ** 2) * (freqs.view(1, 1, 1, 1, -1) ** 2)
        )
        fourier_sin = (torch.sin(angles) * damp).reshape(bsz, nat, nat, 3 * self.num_fourier)
        fourier_cos = (torch.cos(angles) * damp).reshape(bsz, nat, nat, 3 * self.num_fourier)

        # Symmetric lattice Gram matrix (O(3)-invariant 6 components)
        gram = torch.matmul(lattices, lattices.transpose(-1, -2))
        gram_vec = torch.stack(
            [
                gram[:, 0, 0],
                gram[:, 1, 1],
                gram[:, 2, 2],
                gram[:, 0, 1],
                gram[:, 0, 2],
                gram[:, 1, 2],
            ],
            dim=-1,
        )  # (B, 6)
        gram_exp = gram_vec.view(bsz, 1, 1, 6).expand(-1, nat, nat, -1)

        hi = atom_feats.unsqueeze(2).expand(-1, -1, nat, -1)
        hj = atom_feats.unsqueeze(1).expand(-1, nat, -1, -1)
        edge_in = torch.cat([hi, hj, gram_exp, fourier_sin, fourier_cos], dim=-1)
        edge_msg = self.edge_mlp(edge_in) + self.sigma_proj(sigma_t).unsqueeze(2)

        node_agg = edge_msg.mean(dim=2)  # (B, N, H)
        score_frac = self.coord_score_head(node_agg)  # (B, N, 3)

        # Predict symmetric lattice strain & update lattice
        raw_lat = self.lattice_score_head(node_agg.mean(dim=1)).view(bsz, 3, 3)
        strain = 0.5 * (raw_lat + raw_lat.transpose(-1, -2))
        score_lattice = torch.matmul(lattices, strain)

        step = 0.1 * sigma_t
        frac_updated = frac_coords + step * score_frac
        # Smooth periodic torus coordinates (avoids 0/1 wrap discontinuity)
        torus_sin = torch.sin(two_pi * frac_updated).contiguous()
        torus_cos = torch.cos(two_pi * frac_updated).contiguous()
        lattice_next = (lattices + step * score_lattice).contiguous()
        return score_frac.contiguous(), lattice_next, torus_sin, torus_cos
