"""
AlphaFoldRecyclingEmbedder - recycle previous structure/MSA/pair predictions
into the next AlphaFold iteration.

Static source:
  github_repos/alphafold/alphafold/model/modules.py:334-405, 1949-1972

Core operation:
  1. Convert previous atom positions to pseudo-beta pair distances.
  2. Bin distances into a recycled distogram feature and project it to pair space.
  3. Add normalized previous pair activations to the current pair activations.
  4. Add normalized previous MSA first-row activations to the current MSA row.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, msa_channel, pair_channel, num_bins):
        super().__init__()
        self.msa_norm = nn.LayerNorm(msa_channel)
        self.pair_norm = nn.LayerNorm(pair_channel)
        self.dist_proj = nn.Linear(num_bins, pair_channel)
        self.num_bins = num_bins

    def forward(self, msa_act, pair_act, prev_msa_first_row, prev_pair, prev_pos):
        ca_pos = prev_pos[:, 1]
        dist2 = torch.cdist(ca_pos, ca_pos).pow(2)
        bins = torch.linspace(2.0, 22.0, self.num_bins - 1, device=prev_pos.device).pow(2)
        dist_bins = torch.sum(dist2[..., None] > bins, dim=-1)
        dist_one_hot = F.one_hot(dist_bins, self.num_bins).to(dtype=pair_act.dtype)
        pair_update = self.dist_proj(dist_one_hot) + self.pair_norm(prev_pair)
        msa_out = msa_act.clone()
        msa_out[0] = msa_out[0] + self.msa_norm(prev_msa_first_row)
        return msa_out, pair_act + pair_update


N_SEQ = 8
N_RES = 32
MSA_CHANNEL = 64
PAIR_CHANNEL = 128
NUM_BINS = 32
N_ATOM = 37


def get_inputs():
    torch.manual_seed(42)
    msa = torch.randn(N_SEQ, N_RES, MSA_CHANNEL, dtype=torch.float32)
    pair = torch.randn(N_RES, N_RES, PAIR_CHANNEL, dtype=torch.float32)
    prev_msa = torch.randn(N_RES, MSA_CHANNEL, dtype=torch.float32)
    prev_pair = torch.randn(N_RES, N_RES, PAIR_CHANNEL, dtype=torch.float32)
    prev_pos = torch.randn(N_RES, N_ATOM, 3, dtype=torch.float32)
    return [msa, pair, prev_msa, prev_pair, prev_pos]


def get_init_inputs():
    return [MSA_CHANNEL, PAIR_CHANNEL, NUM_BINS]
