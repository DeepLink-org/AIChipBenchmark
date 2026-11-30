"""
AlphaFold3PairformerSinglePairFusion - Pairformer iteration that fuses pair and
single token representations.

Static source:
  github_repos/alphafold3/src/alphafold3/model/network/modules.py:422-535

Core operation:
  1. Update pair activations with outgoing/incoming triangle multiplication.
  2. Run row/column pair attention over the pair grid.
  3. Project pair activations to per-head logits for single-token attention.
  4. Update the single representation with pair-biased self-attention.
"""

import math

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, pair_channel, single_channel, num_heads):
        super().__init__()
        assert single_channel % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = single_channel // num_heads
        self.pair_norm = nn.LayerNorm(pair_channel)
        self.pair_transition = nn.Sequential(
            nn.Linear(pair_channel, pair_channel * 2),
            nn.GELU(),
            nn.Linear(pair_channel * 2, pair_channel),
        )
        self.pair_logits = nn.Linear(pair_channel, num_heads)
        self.single_norm = nn.LayerNorm(single_channel)
        self.qkv = nn.Linear(single_channel, single_channel * 3)
        self.single_out = nn.Linear(single_channel, single_channel)
        self.single_transition = nn.Sequential(
            nn.LayerNorm(single_channel),
            nn.Linear(single_channel, single_channel * 2),
            nn.GELU(),
            nn.Linear(single_channel * 2, single_channel),
        )

    def _triangle_update(self, pair_act, pair_mask, equation):
        act = self.pair_norm(pair_act) * pair_mask[..., None].to(dtype=pair_act.dtype)
        return torch.einsum(equation, act, act) / max(pair_act.shape[0], 1)

    def forward(self, pair_act, pair_mask, single_act, seq_mask):
        pair_act = pair_act + self._triangle_update(pair_act, pair_mask, "ikc,jkc->ijc")
        pair_act = pair_act + self._triangle_update(pair_act, pair_mask, "kjc,kic->ijc")
        pair_act = pair_act + self.pair_transition(self.pair_norm(pair_act))

        residues = single_act.shape[0]
        pair_bias = self.pair_logits(self.pair_norm(pair_act)).permute(2, 0, 1)
        qkv = self.qkv(self.single_norm(single_act)).view(residues, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=1)
        logits = torch.einsum("ihd,jhd->hij", q, k) / math.sqrt(self.head_dim)
        logits = logits + pair_bias
        logits = logits.masked_fill(~(seq_mask[:, None] * seq_mask[None, :]).bool().unsqueeze(0), -1e9)
        attn = torch.softmax(logits, dim=-1)
        single_update = torch.einsum("hij,jhd->ihd", attn, v).reshape(residues, -1)
        single_act = single_act + self.single_out(single_update)
        single_act = single_act + self.single_transition(single_act)
        return pair_act, single_act


N_RES = 32
PAIR_CHANNEL = 128
SINGLE_CHANNEL = 384
NUM_HEADS = 8


def get_inputs():
    torch.manual_seed(42)
    pair = torch.randn(N_RES, N_RES, PAIR_CHANNEL, dtype=torch.float32)
    pair_mask = torch.ones(N_RES, N_RES, dtype=torch.float32)
    single = torch.randn(N_RES, SINGLE_CHANNEL, dtype=torch.float32)
    seq_mask = torch.ones(N_RES, dtype=torch.float32)
    return [pair, pair_mask, single, seq_mask]


def get_init_inputs():
    return [PAIR_CHANNEL, SINGLE_CHANNEL, NUM_HEADS]
