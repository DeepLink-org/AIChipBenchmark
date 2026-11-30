"""
AlphaFoldTriangleAttention - triangle-aware axial attention over residue-pair
representations.

Static source:
  github_repos/alphafold/alphafold/model/modules.py:963-1015

Core operation:
  1. Normalize pair activations.
  2. Project the pair representation to a non-batched per-head triangle bias.
  3. Run row or column axial attention over residue-pair edges.
  4. Return the pair update in the original orientation.
"""

import math

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, pair_channel, num_heads, orientation="per_row"):
        super().__init__()
        assert pair_channel % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = pair_channel // num_heads
        self.orientation = orientation
        self.norm = nn.LayerNorm(pair_channel)
        self.triangle_bias = nn.Linear(pair_channel, num_heads, bias=False)
        self.qkv = nn.Linear(pair_channel, pair_channel * 3)
        self.out = nn.Linear(pair_channel, pair_channel)

    def forward(self, pair_act, pair_mask):
        if self.orientation == "per_column":
            pair_act = pair_act.transpose(0, 1)
            pair_mask = pair_mask.transpose(0, 1)
        act = self.norm(pair_act)
        residues = act.shape[0]
        qkv = self.qkv(act).view(residues, residues, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        logits = torch.einsum("iqhd,ikhd->ihqk", q, k) / math.sqrt(self.head_dim)
        logits = logits + self.triangle_bias(act).permute(2, 0, 1).unsqueeze(0)
        logits = logits.masked_fill(~pair_mask[:, None, None, :].bool(), -1e9)
        attn = torch.softmax(logits, dim=-1)
        out = torch.einsum("ihqk,ikhd->iqhd", attn, v).reshape(residues, residues, -1)
        out = self.out(out)
        return out.transpose(0, 1) if self.orientation == "per_column" else out


N_RES = 32
PAIR_CHANNEL = 128
NUM_HEADS = 8


def get_inputs():
    torch.manual_seed(42)
    pair = torch.randn(N_RES, N_RES, PAIR_CHANNEL, dtype=torch.float32)
    mask = torch.ones(N_RES, N_RES, dtype=torch.float32)
    return [pair, mask]


def get_init_inputs():
    return [PAIR_CHANNEL, NUM_HEADS, "per_row"]
