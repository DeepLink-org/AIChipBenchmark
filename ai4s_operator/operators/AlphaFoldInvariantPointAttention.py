"""
AlphaFoldInvariantPointAttention - geometry-aware fusion of single, pair and
3D residue-frame features in the structure module.

Static source:
  github_repos/alphafold/alphafold/model/folding.py:37-187

Core operation:
  1. Project scalar queries/keys/values from single-residue activations.
  2. Project query/key/value points and compare them in 3D global coordinates.
  3. Add pair-representation attention bias to scalar and point logits.
  4. Use the shared attention weights to aggregate scalar, point and pair values.
"""

import math

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, single_channel, pair_channel, num_heads, point_dim):
        super().__init__()
        assert single_channel % num_heads == 0
        self.num_heads = num_heads
        self.scalar_dim = single_channel // num_heads
        self.point_dim = point_dim
        self.q_scalar = nn.Linear(single_channel, single_channel)
        self.kv_scalar = nn.Linear(single_channel, single_channel * 2)
        self.q_point = nn.Linear(single_channel, num_heads * point_dim * 3)
        self.k_point = nn.Linear(single_channel, num_heads * point_dim * 3)
        self.v_point = nn.Linear(single_channel, num_heads * point_dim * 3)
        self.pair_bias = nn.Linear(pair_channel, num_heads)
        self.out = nn.Linear(single_channel + num_heads * point_dim * 4 + num_heads * pair_channel, single_channel)

    def forward(self, single_act, pair_act, mask, rigid_trans):
        residues = single_act.shape[0]
        q = self.q_scalar(single_act).view(residues, self.num_heads, self.scalar_dim)
        kv = self.kv_scalar(single_act).view(residues, self.num_heads, self.scalar_dim * 2)
        k, v = kv.split(self.scalar_dim, dim=-1)
        scalar_logits = torch.einsum("ihd,jhd->hij", q, k) / math.sqrt(self.scalar_dim)

        q_pt = self.q_point(single_act).view(residues, self.num_heads, self.point_dim, 3) + rigid_trans[:, None, None, :]
        k_pt = self.k_point(single_act).view(residues, self.num_heads, self.point_dim, 3) + rigid_trans[:, None, None, :]
        v_pt = self.v_point(single_act).view(residues, self.num_heads, self.point_dim, 3) + rigid_trans[:, None, None, :]
        dist2 = (q_pt[:, None] - k_pt[None]).pow(2).sum(dim=(-1, -2)).permute(2, 0, 1)
        pair_logits = self.pair_bias(pair_act).permute(2, 0, 1)
        logits = scalar_logits - 0.5 * dist2 + pair_logits
        pair_mask = (mask[:, None] * mask[None, :]).bool()
        logits = logits.masked_fill(~pair_mask.unsqueeze(0), -1e9)
        attn = torch.softmax(logits, dim=-1)

        scalar_out = torch.einsum("hij,jhd->ihd", attn, v).reshape(residues, -1)
        point_out = torch.einsum("hij,jhpd->ihpd", attn, v_pt)
        point_norm = torch.sqrt(point_out.pow(2).sum(dim=-1) + 1e-8)
        point_features = torch.cat((point_out.reshape(residues, -1), point_norm.reshape(residues, -1)), dim=-1)
        pair_out = torch.einsum("hij,ijc->ihc", attn, pair_act).reshape(residues, -1)
        return self.out(torch.cat((scalar_out, point_features, pair_out), dim=-1))


N_RES = 32
SINGLE_CHANNEL = 128
PAIR_CHANNEL = 64
NUM_HEADS = 8
POINT_DIM = 4


def get_inputs():
    torch.manual_seed(42)
    single = torch.randn(N_RES, SINGLE_CHANNEL, dtype=torch.float32)
    pair = torch.randn(N_RES, N_RES, PAIR_CHANNEL, dtype=torch.float32)
    mask = torch.ones(N_RES, dtype=torch.float32)
    rigid_trans = torch.randn(N_RES, 3, dtype=torch.float32)
    return [single, pair, mask, rigid_trans]


def get_init_inputs():
    return [SINGLE_CHANNEL, PAIR_CHANNEL, NUM_HEADS, POINT_DIM]
