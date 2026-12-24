"""
pde_single operator (MindScience MindSPONGE.AlphaFold3.confidences).

Computes per-token Expected Predicted Distance Error (PDE) in AlphaFold3 by
symmetrizing pairwise distance-error logits, taking expected error over the 64
distance bins (0.25..31.75 Angstrom), masking diagonal self-pairs and invalid
tokens, and averaging over partner tokens.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

PROFILES = {
    "protein_medium": {
        "batch_size": 4,
        "num_tokens": 192,
        "num_bins": 64,
    },
    "protein_large": {
        "batch_size": 8,
        "num_tokens": 256,
        "num_bins": 64,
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
    return [cfg["num_bins"]]


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)

    pde_logits = torch.randn(
        cfg["batch_size"],
        cfg["num_tokens"],
        cfg["num_tokens"],
        cfg["num_bins"],
        generator=gen,
        dtype=torch.float32,
    )
    token_mask = (
        torch.rand(cfg["batch_size"], cfg["num_tokens"], generator=gen, dtype=torch.float32) > 0.1
    ).to(torch.float32)
    return [pde_logits, token_mask]


class Model(nn.Module):
    def __init__(self, num_bins: int = 64) -> None:
        super().__init__()
        self.num_bins = int(num_bins)
        bin_centers = torch.linspace(0.25, 31.75, self.num_bins, dtype=torch.float32)
        self.register_buffer("bin_centers", bin_centers)

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(
        self,
        pde_logits: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> torch.Tensor:
        n = pde_logits.shape[1]
        sym_logits = 0.5 * (pde_logits + pde_logits.transpose(1, 2))
        probs = F.softmax(sym_logits, dim=-1)
        centers = self.bin_centers.to(dtype=pde_logits.dtype)
        pde_matrix = torch.sum(probs * centers, dim=-1)  # (B, N, N)

        off_diag = 1.0 - torch.eye(n, device=pde_logits.device, dtype=pde_logits.dtype).unsqueeze(0)
        pair_mask = token_mask.unsqueeze(2) * token_mask.unsqueeze(1) * off_diag

        row_sum = (pde_matrix * pair_mask).sum(dim=-1)
        row_cnt = pair_mask.sum(dim=-1).clamp_min(1.0)
        per_token_pde = (row_sum / row_cnt) * token_mask
        return per_token_pde.contiguous()
