"""
AlphaFold3AtomCrossAttentionEncoder - per-atom cross-attention encoder that
maps atom subsets back to token features.

Static source:
  github_repos/alphafold3/src/alphafold3/model/network/atom_cross_attention.py:126-345

Core operation:
  1. Combine atom coordinate features with token-level single conditioning.
  2. Build atom-pair conditioning from query/key atom features, trunk pair
     conditioning and reference coordinate offsets.
  3. Cross-attend query atoms to local key atoms.
  4. Aggregate atom-query features back to token-level features.
"""

import math

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, single_channel, pair_channel, atom_channel, token_channel, num_heads):
        super().__init__()
        assert atom_channel % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = atom_channel // num_heads
        self.atom_proj = nn.Linear(3, atom_channel)
        self.single_proj = nn.Linear(single_channel, atom_channel)
        self.pair_proj = nn.Linear(pair_channel, num_heads)
        self.offset_proj = nn.Linear(4, num_heads)
        self.q = nn.Linear(atom_channel, atom_channel)
        self.k = nn.Linear(atom_channel, atom_channel)
        self.v = nn.Linear(atom_channel, atom_channel)
        self.out = nn.Linear(atom_channel, token_channel)

    def forward(self, atom_pos, atom_mask, trunk_single, trunk_pair):
        # Flatten token atoms as the query/key atom set for a compact static core.
        n_token, n_atom, _ = atom_pos.shape
        atom_act = self.atom_proj(atom_pos) + self.single_proj(trunk_single)[:, None, :]
        flat_act = atom_act.reshape(n_token * n_atom, -1)
        flat_pos = atom_pos.reshape(n_token * n_atom, 3)
        flat_mask = atom_mask.reshape(n_token * n_atom)

        q = self.q(flat_act).view(-1, self.num_heads, self.head_dim)
        k = self.k(flat_act).view(-1, self.num_heads, self.head_dim)
        v = self.v(flat_act).view(-1, self.num_heads, self.head_dim)
        logits = torch.einsum("ihd,jhd->hij", q, k) / math.sqrt(self.head_dim)

        token_pair_bias = self.pair_proj(trunk_pair).permute(2, 0, 1)
        atom_to_token = torch.arange(n_token, device=atom_pos.device).repeat_interleave(n_atom)
        logits = logits + token_pair_bias[:, atom_to_token][:, :, atom_to_token]

        offsets = flat_pos[:, None, :] - flat_pos[None, :, :]
        dist = torch.sum(offsets.pow(2), dim=-1, keepdim=True)
        offset_feat = torch.cat((offsets, 1.0 / (1.0 + dist)), dim=-1)
        logits = logits + self.offset_proj(offset_feat).permute(2, 0, 1)
        logits = logits.masked_fill(~(flat_mask[:, None] * flat_mask[None, :]).bool().unsqueeze(0), -1e9)

        attn = torch.softmax(logits, dim=-1)
        flat_out = torch.einsum("hij,jhd->ihd", attn, v).reshape(n_token, n_atom, -1)
        token_out = self.out(flat_out).sum(dim=1) / atom_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        return token_out


N_TOKEN = 24
MAX_ATOMS = 8
SINGLE_CHANNEL = 384
PAIR_CHANNEL = 128
ATOM_CHANNEL = 128
TOKEN_CHANNEL = 384
NUM_HEADS = 8


def get_inputs():
    torch.manual_seed(42)
    atom_pos = torch.randn(N_TOKEN, MAX_ATOMS, 3, dtype=torch.float32)
    atom_mask = torch.ones(N_TOKEN, MAX_ATOMS, dtype=torch.float32)
    single = torch.randn(N_TOKEN, SINGLE_CHANNEL, dtype=torch.float32)
    pair = torch.randn(N_TOKEN, N_TOKEN, PAIR_CHANNEL, dtype=torch.float32)
    return [atom_pos, atom_mask, single, pair]


def get_init_inputs():
    return [SINGLE_CHANNEL, PAIR_CHANNEL, ATOM_CHANNEL, TOKEN_CHANNEL, NUM_HEADS]
