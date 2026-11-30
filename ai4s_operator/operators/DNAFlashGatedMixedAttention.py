"""
DNAFlashGatedMixedAttention - FLASH gated quadratic/linear attention mixer used
in DNAFlash sequence modeling.

Static source:
  repos/isyslab__DNAFlash/dnaflash.py:
  FLASH.forward

Core operation:
  1. Pre-normalize DNA token hidden states.
  2. Project values, gates, and shared q/k features.
  3. Split q/k into quadratic and linear attention branches with learned
     offset-scale heads.
  4. Compute local grouped quadratic attention plus global linear attention.
  5. Gate the sum of both branches, project out, and add the residual.

Notes:
  - This is a static candidate, not yet validated with runtime profiler evidence.
  - The source also supports rotary embeddings, token shift, masks, and causal
    mode; this sample keeps the non-causal unmasked path explicit.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _pad_to_group(x, group_size):
    seq_len = x.shape[1]
    padding = (group_size - seq_len % group_size) % group_size
    if padding:
        x = F.pad(x, (0, 0, 0, padding), value=0.0)
    return x, padding


class OffsetScale(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(heads, dim))
        self.beta = nn.Parameter(torch.zeros(heads, dim))
        nn.init.normal_(self.gamma, std=0.02)

    def forward(self, x):
        out = torch.einsum("...d,hd->...hd", x, self.gamma) + self.beta
        return out.unbind(dim=-2)


class Model(nn.Module):
    def __init__(self, dim, group_size, query_key_dim, expansion_factor):
        super().__init__()
        hidden_dim = int(dim * expansion_factor)
        self.group_size = group_size
        self.norm = nn.LayerNorm(dim)
        self.to_hidden = nn.Sequential(nn.Linear(dim, hidden_dim * 2), nn.SiLU())
        self.to_qk = nn.Sequential(nn.Linear(dim, query_key_dim), nn.SiLU())
        self.qk_offset_scale = OffsetScale(query_key_dim, heads=4)
        self.to_out = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        batch, seq_len, _ = x.shape
        group_size = self.group_size

        normed_x = self.norm(x)
        value, gate = self.to_hidden(normed_x).chunk(2, dim=-1)
        qk = self.to_qk(normed_x)
        quad_q, lin_q, quad_k, lin_k = self.qk_offset_scale(qk)

        quad_q, padding = _pad_to_group(quad_q, group_size)
        quad_k, _ = _pad_to_group(quad_k, group_size)
        lin_q, _ = _pad_to_group(lin_q, group_size)
        lin_k, _ = _pad_to_group(lin_k, group_size)
        value, _ = _pad_to_group(value, group_size)

        groups = quad_q.shape[1] // group_size
        quad_q = quad_q.view(batch, groups, group_size, -1)
        quad_k = quad_k.view(batch, groups, group_size, -1)
        lin_q = lin_q.view(batch, groups, group_size, -1)
        lin_k = lin_k.view(batch, groups, group_size, -1)
        value = value.view(batch, groups, group_size, -1)

        sim = torch.einsum("bgid,bgjd->bgij", quad_q, quad_k) / group_size
        attn = F.relu(sim).pow(2)
        quad_out = torch.einsum("bgij,bgje->bgie", attn, value)

        lin_kv = torch.einsum("bgnd,bgne->bde", lin_k, value) / max(seq_len, 1)
        lin_out = torch.einsum("bgnd,bde->bgne", lin_q, lin_kv)

        quad_out = quad_out.reshape(batch, groups * group_size, -1)[:, :seq_len]
        lin_out = lin_out.reshape(batch, groups * group_size, -1)[:, :seq_len]
        if padding:
            gate = gate[:, :seq_len]

        out = gate * (quad_out + lin_out)
        return self.to_out(out) + x


DIM = 128
GROUP_SIZE = 16
QUERY_KEY_DIM = 32
EXPANSION_FACTOR = 2.0
SEQ_LEN = 64


def get_inputs():
    torch.manual_seed(42)
    return [torch.randn(2, SEQ_LEN, DIM, dtype=torch.float32)]


def get_init_inputs():
    return [DIM, GROUP_SIZE, QUERY_KEY_DIM, EXPANSION_FACTOR]
