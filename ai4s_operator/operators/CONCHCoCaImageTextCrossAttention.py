"""
CONCHCoCaImageTextCrossAttention - CoCa multimodal decoder cross-attention for
pathology image tokens and caption text tokens.

Static source:
  github_repos/CONCH/conch/open_clip_custom/transformer.py:452-581
  github_repos/CONCH/conch/open_clip_custom/coca_model.py:229-245

Core operation:
  1. Run causal self-attention over caption text tokens.
  2. Cross-attend the text stream to image token embeddings.
  3. Apply residual MLP updates and final projection to caption logits/features.

Notes:
  - This is a static candidate, not yet validated with runtime profiler evidence.
  - The public CONCH README notes the released public weights removed the CoCa
    decoder weights; this sample reflects the source code path, not a guaranteed
    active path in every released checkpoint.
"""

import torch
import torch.nn as nn


class ResidualCrossBlock(nn.Module):
    def __init__(self, width, heads, mlp_ratio):
        super().__init__()
        self.ln_self = nn.LayerNorm(width)
        self.self_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ln_cross_q = nn.LayerNorm(width)
        self.ln_cross_kv = nn.LayerNorm(width)
        self.cross_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ln_mlp = nn.LayerNorm(width)
        hidden = int(width * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, text_embs, image_embs, attn_mask=None):
        q = self.ln_self(text_embs)
        text_embs = text_embs + self.self_attn(q, q, q, attn_mask=attn_mask, need_weights=False)[0]
        q = self.ln_cross_q(text_embs)
        kv = self.ln_cross_kv(image_embs)
        text_embs = text_embs + self.cross_attn(q, kv, kv, need_weights=False)[0]
        return text_embs + self.mlp(self.ln_mlp(text_embs))


class Model(nn.Module):
    def __init__(self, width, heads, layers, output_dim):
        super().__init__()
        self.blocks = nn.ModuleList([ResidualCrossBlock(width, heads, 4.0) for _ in range(layers)])
        self.ln_final = nn.LayerNorm(width)
        self.text_projection = nn.Parameter(torch.randn(width, output_dim) * width ** -0.5)

    def forward(self, image_embs, text_embs):
        seq_len = text_embs.shape[1]
        attn_mask = torch.empty(seq_len, seq_len, device=text_embs.device, dtype=text_embs.dtype)
        attn_mask.fill_(float("-inf"))
        attn_mask.triu_(1)
        for block in self.blocks:
            text_embs = block(text_embs, image_embs, attn_mask=attn_mask)
        return self.ln_final(text_embs) @ self.text_projection


BATCH = 2
IMAGE_TOKENS = 64
TEXT_TOKENS = 16
WIDTH = 512
HEADS = 8
LAYERS = 2
OUTPUT_DIM = 512


def get_inputs():
    torch.manual_seed(42)
    image_embs = torch.randn(BATCH, IMAGE_TOKENS, WIDTH, dtype=torch.float32)
    text_embs = torch.randn(BATCH, TEXT_TOKENS, WIDTH, dtype=torch.float32)
    return [image_embs, text_embs]


def get_init_inputs():
    return [WIDTH, HEADS, LAYERS, OUTPUT_DIM]
