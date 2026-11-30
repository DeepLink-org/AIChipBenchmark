"""
AlphaFold3DiffusionConditionedTokenUpdate - diffusion head token update
conditioned by single, pair and noisy atom coordinates.

Static source:
  github_repos/alphafold3/src/alphafold3/model/network/diffusion_head.py:110-305
  github_repos/alphafold3/src/alphafold3/model/network/diffusion_transformer.py:129-235

Core operation:
  1. Normalize noisy atom coordinates by the diffusion noise level.
  2. Pool per-atom coordinate features to token features.
  3. Add trunk single conditioning and pair-conditioned attention logits.
  4. Run a gated token self-attention update and produce per-atom position updates.
"""

import math

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, single_channel, pair_channel, token_channel, num_heads):
        super().__init__()
        assert token_channel % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = token_channel // num_heads
        self.atom_to_token = nn.Linear(3, token_channel)
        self.single_proj = nn.Linear(single_channel, token_channel)
        self.pair_logits = nn.Linear(pair_channel, num_heads)
        self.norm = nn.LayerNorm(token_channel)
        self.qkv = nn.Linear(token_channel, token_channel * 3)
        self.gate = nn.Linear(token_channel, token_channel)
        self.out = nn.Linear(token_channel, token_channel)
        self.position_update = nn.Linear(token_channel, 3)

    def forward(self, positions_noisy, atom_mask, noise_level, trunk_single, trunk_pair):
        scale = torch.sqrt(noise_level * noise_level + 1.0)
        atom_feat = self.atom_to_token(positions_noisy / scale) * atom_mask[..., None]
        token_feat = atom_feat.sum(dim=1) / atom_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        token_feat = token_feat + self.single_proj(trunk_single)

        residues = token_feat.shape[0]
        qkv = self.qkv(self.norm(token_feat)).view(residues, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=1)
        logits = torch.einsum("ihd,jhd->hij", q, k) / math.sqrt(self.head_dim)
        logits = logits + self.pair_logits(trunk_pair).permute(2, 0, 1)
        attn = torch.softmax(logits, dim=-1)
        update = torch.einsum("hij,jhd->ihd", attn, v).reshape(residues, -1)
        update = self.out(update * torch.sigmoid(self.gate(token_feat)))
        token_feat = token_feat + update
        atom_update = self.position_update(token_feat)[:, None, :]
        return positions_noisy + atom_update * atom_mask[..., None]


N_TOKEN = 32
MAX_ATOMS = 14
SINGLE_CHANNEL = 384
PAIR_CHANNEL = 128
TOKEN_CHANNEL = 256
NUM_HEADS = 8


def get_inputs():
    torch.manual_seed(42)
    pos = torch.randn(N_TOKEN, MAX_ATOMS, 3, dtype=torch.float32)
    atom_mask = torch.ones(N_TOKEN, MAX_ATOMS, dtype=torch.float32)
    noise = torch.tensor(1.0, dtype=torch.float32)
    single = torch.randn(N_TOKEN, SINGLE_CHANNEL, dtype=torch.float32)
    pair = torch.randn(N_TOKEN, N_TOKEN, PAIR_CHANNEL, dtype=torch.float32)
    return [pos, atom_mask, noise, single, pair]


def get_init_inputs():
    return [SINGLE_CHANNEL, PAIR_CHANNEL, TOKEN_CHANNEL, NUM_HEADS]
