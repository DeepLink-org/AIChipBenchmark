"""
CONCHAttentionalVisualPoolProjection - pathology image-token attentional pooling
and contrastive projection.

Static source:
  github_repos/CONCH/conch/open_clip_custom/transformer.py:161-188
  github_repos/CONCH/conch/open_clip_custom/vision_tower.py:46-64, 121-145

Core operation:
  1. Normalize pathology image tokens from the visual trunk.
  2. Repeat learned query tokens for the batch.
  3. Cross-attend learned queries to image patch tokens.
  4. Normalize the pooled contrastive token and apply the learned projection.

Notes:
  - This is a static candidate, not yet validated with runtime profiler evidence.
  - The source supports both contrastive and caption token pools; this sample
    implements the single-query contrastive pooling path.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, context_dim, embed_dim, num_heads, num_queries):
        super().__init__()
        self.query = nn.Parameter(torch.randn(num_queries, embed_dim))
        self.ln_q = nn.LayerNorm(embed_dim)
        self.ln_k = nn.LayerNorm(context_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, kdim=context_dim, vdim=context_dim)
        self.ln_out = nn.LayerNorm(embed_dim)
        self.proj = nn.Parameter(context_dim ** -0.5 * torch.randn(embed_dim, embed_dim))

    def forward(self, image_tokens):
        key_value = self.ln_k(image_tokens).permute(1, 0, 2)
        batch = image_tokens.shape[0]
        query = self.ln_q(self.query).unsqueeze(1).repeat(1, batch, 1)
        pooled = self.attn(query, key_value, key_value, need_weights=False)[0].permute(1, 0, 2)
        pooled = self.ln_out(pooled)[:, 0]
        pooled = pooled @ self.proj
        return F.normalize(pooled, dim=-1)


BATCH = 2
NUM_IMAGE_TOKENS = 257
CONTEXT_DIM = 768
EMBED_DIM = 512
NUM_HEADS = 8
NUM_QUERIES = 1


def get_inputs():
    torch.manual_seed(42)
    return [torch.randn(BATCH, NUM_IMAGE_TOKENS, CONTEXT_DIM, dtype=torch.float32)]


def get_init_inputs():
    return [CONTEXT_DIM, EMBED_DIM, NUM_HEADS, NUM_QUERIES]
