"""
AlphaFoldTemplatePointwiseAttention - fuse template pair representations into
the query pair representation.

Static source:
  github_repos/alphafold/alphafold/model/modules.py:2258-2330

Core operation:
  1. Flatten each residue-pair query to a one-token query sequence.
  2. Treat the same residue-pair features across templates as memory tokens.
  3. Cross-attend query pair features to template pair features.
  4. Reshape the fused update back to [residue, residue, channel].
"""

import math

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, query_channel, template_channel, num_heads):
        super().__init__()
        assert query_channel % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = query_channel // num_heads
        self.q = nn.Linear(query_channel, query_channel)
        self.k = nn.Linear(template_channel, query_channel)
        self.v = nn.Linear(template_channel, query_channel)
        self.out = nn.Linear(query_channel, query_channel)

    def forward(self, query_pair, template_pair, template_mask):
        n_res = query_pair.shape[0]
        n_templates = template_pair.shape[0]
        q = self.q(query_pair.reshape(n_res * n_res, 1, -1))
        kv = template_pair.permute(1, 2, 0, 3).reshape(n_res * n_res, n_templates, -1)
        q = q.view(n_res * n_res, 1, self.num_heads, self.head_dim)
        k = self.k(kv).view(n_res * n_res, n_templates, self.num_heads, self.head_dim)
        v = self.v(kv).view(n_res * n_res, n_templates, self.num_heads, self.head_dim)
        logits = torch.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(self.head_dim)
        logits = logits.masked_fill(~template_mask[None, None, None, :].bool(), -1e9)
        attn = torch.softmax(logits, dim=-1)
        out = torch.einsum("bhqk,bkhd->bqhd", attn, v).reshape(n_res * n_res, 1, -1)
        return self.out(out).reshape(n_res, n_res, -1)


N_TEMPLATE = 4
N_RES = 24
QUERY_CHANNEL = 128
TEMPLATE_CHANNEL = 64
NUM_HEADS = 8


def get_inputs():
    torch.manual_seed(42)
    query = torch.randn(N_RES, N_RES, QUERY_CHANNEL, dtype=torch.float32)
    templ = torch.randn(N_TEMPLATE, N_RES, N_RES, TEMPLATE_CHANNEL, dtype=torch.float32)
    mask = torch.ones(N_TEMPLATE, dtype=torch.float32)
    return [query, templ, mask]


def get_init_inputs():
    return [QUERY_CHANNEL, TEMPLATE_CHANNEL, NUM_HEADS]
