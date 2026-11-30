"""
AlphaFoldMSARowAttentionWithPairBias - pair-biased row attention over MSA tokens.

Static source:
  github_repos/alphafold/alphafold/model/modules.py:795-844

Core operation:
  1. Normalize MSA and pair representations.
  2. Project the pair representation to per-head attention logit bias.
  3. Run row-wise MSA self-attention over residues with the pair bias.
  4. Project the attended values back to MSA channel space.
"""

import math

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, msa_channel, pair_channel, num_heads):
        super().__init__()
        assert msa_channel % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = msa_channel // num_heads
        self.msa_norm = nn.LayerNorm(msa_channel)
        self.pair_norm = nn.LayerNorm(pair_channel)
        self.pair_bias = nn.Linear(pair_channel, num_heads, bias=False)
        self.qkv = nn.Linear(msa_channel, msa_channel * 3)
        self.out = nn.Linear(msa_channel, msa_channel)

    def forward(self, msa_act, msa_mask, pair_act):
        seqs, residues, _ = msa_act.shape
        msa = self.msa_norm(msa_act)
        qkv = self.qkv(msa).view(seqs, residues, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        logits = torch.einsum("sihd,sjhd->shij", q, k) / math.sqrt(self.head_dim)
        logits = logits + self.pair_bias(self.pair_norm(pair_act)).permute(2, 0, 1).unsqueeze(0)
        key_mask = msa_mask[:, None, None, :].bool()
        logits = logits.masked_fill(~key_mask, -1e9)
        attn = torch.softmax(logits, dim=-1)
        out = torch.einsum("shij,sjhd->sihd", attn, v).reshape(seqs, residues, -1)
        return self.out(out)


N_SEQ = 8
N_RES = 32
MSA_CHANNEL = 64
PAIR_CHANNEL = 128
NUM_HEADS = 8


def get_inputs():
    torch.manual_seed(42)
    msa = torch.randn(N_SEQ, N_RES, MSA_CHANNEL, dtype=torch.float32)
    mask = torch.ones(N_SEQ, N_RES, dtype=torch.float32)
    pair = torch.randn(N_RES, N_RES, PAIR_CHANNEL, dtype=torch.float32)
    return [msa, mask, pair]


def get_init_inputs():
    return [MSA_CHANNEL, PAIR_CHANNEL, NUM_HEADS]
