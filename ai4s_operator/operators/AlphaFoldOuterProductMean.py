"""
AlphaFoldOuterProductMean - fuse MSA representation into residue-pair features.

Static source:
  github_repos/alphafold/alphafold/model/modules.py:1600-1668

Core operation:
  1. Normalize MSA activations.
  2. Project each MSA token to left/right outer-product channels.
  3. Apply the MSA mask and average outer products over the MSA sequence axis.
  4. Project the resulting [residue, residue, channel*channel] tensor into the
     pair representation channel space.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, msa_channel, outer_channel, pair_channel):
        super().__init__()
        self.norm = nn.LayerNorm(msa_channel)
        self.left_projection = nn.Linear(msa_channel, outer_channel)
        self.right_projection = nn.Linear(msa_channel, outer_channel)
        self.output = nn.Linear(outer_channel * outer_channel, pair_channel)

    def forward(self, msa_act, msa_mask):
        mask = msa_mask.unsqueeze(-1).to(dtype=msa_act.dtype)
        act = self.norm(msa_act)
        left = self.left_projection(act) * mask
        right = self.right_projection(act) * mask
        outer = torch.einsum("sic,sjd->ijcd", left, right)
        denom = torch.einsum("si,sj->ij", msa_mask.float(), msa_mask.float()).clamp_min(1e-6)
        outer = outer / denom[..., None, None]
        return self.output(outer.flatten(-2))


N_SEQ = 8
N_RES = 32
MSA_CHANNEL = 64
OUTER_CHANNEL = 16
PAIR_CHANNEL = 128


def get_inputs():
    torch.manual_seed(42)
    msa = torch.randn(N_SEQ, N_RES, MSA_CHANNEL, dtype=torch.float32)
    mask = torch.ones(N_SEQ, N_RES, dtype=torch.float32)
    return [msa, mask]


def get_init_inputs():
    return [MSA_CHANNEL, OUTER_CHANNEL, PAIR_CHANNEL]
