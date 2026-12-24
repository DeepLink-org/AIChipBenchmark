"""
chain_pair_pde operator (MindScience MindSPONGE.AlphaFold3.confidences).

Computes the AlphaFold3 inter-chain Predicted Distance Error (PDE) matrix from
pairwise distance-error bin logits: symmetrizes logits, takes softmax over the
64 AlphaFold3 distance bins (0.25..31.75 Angstrom), computes expected pairwise
distance error, and averages over all valid token pairs belonging to each
(chain_a, chain_b) pair.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

PROFILES = {
    "complex_medium": {
        "batch_size": 4,
        "num_tokens": 192,
        "num_chains": 6,
        "num_bins": 64,
    },
    "complex_large": {
        "batch_size": 8,
        "num_tokens": 256,
        "num_chains": 8,
        "num_bins": 64,
    },
}

DEFAULT_PROFILE = "complex_medium"


def get_profile(profile_name: str | None = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {list(PROFILES)}")
    return dict(PROFILES[name])


def get_init_inputs(profile_name: str | None = None) -> list:
    cfg = get_profile(profile_name)
    return [cfg["num_chains"], cfg["num_bins"]]


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)

    bsz = cfg["batch_size"]
    n = cfg["num_tokens"]
    c = cfg["num_chains"]
    nbins = cfg["num_bins"]

    pde_logits = torch.randn(bsz, n, n, nbins, generator=gen, dtype=torch.float32)
    # Contiguous chain segments across tokens
    chain_ids = torch.arange(n, dtype=torch.int64) * c // n
    asym_id = chain_ids.unsqueeze(0).expand(bsz, -1).contiguous()
    token_mask = (torch.rand(bsz, n, generator=gen, dtype=torch.float32) > 0.1).to(torch.float32)
    return [pde_logits, asym_id, token_mask]


class Model(nn.Module):
    def __init__(self, num_chains: int = 6, num_bins: int = 64) -> None:
        super().__init__()
        self.num_chains = int(num_chains)
        self.num_bins = int(num_bins)
        # AlphaFold3 PDE bin centers: 0.25, 0.75, ..., 31.75 Angstrom
        bin_centers = torch.linspace(0.25, 31.75, self.num_bins, dtype=torch.float32)
        self.register_buffer("bin_centers", bin_centers)

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(
        self,
        pde_logits: torch.Tensor,
        asym_id: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sym_logits = 0.5 * (pde_logits + pde_logits.transpose(1, 2))
        probs = F.softmax(sym_logits, dim=-1)
        centers = self.bin_centers.to(dtype=pde_logits.dtype)
        pde_matrix = torch.sum(probs * centers, dim=-1)  # (B, N, N)

        chain_oh = F.one_hot(asym_id, num_classes=self.num_chains).to(dtype=pde_logits.dtype)
        masked_oh = chain_oh * token_mask.unsqueeze(-1)  # (B, N, C)

        pair_valid = token_mask.unsqueeze(2) * token_mask.unsqueeze(1)  # (B, N, N)
        weighted_pde = pde_matrix * pair_valid

        pair_sum = torch.einsum("bic,bij,bjd->bcd", masked_oh, weighted_pde, masked_oh)
        pair_cnt = torch.einsum("bic,bij,bjd->bcd", masked_oh, pair_valid, masked_oh)
        chain_pair = pair_sum / pair_cnt.clamp_min(1.0)
        return chain_pair.contiguous(), pde_matrix.contiguous()
