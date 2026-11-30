"""
KRONOSMarkerAwarePatchTokenFusion - marker-channel aware patch token fusion for
spatial proteomics images.

Static source:
  github_repos/KRONOS/kronos/patch_embed.py:58-74
  github_repos/KRONOS/kronos/vision_transformer.py:48-75, 285-320, 360-375

Core operation:
  1. Apply the same 1-channel patch projection to every multiplex marker image.
  2. Concatenate per-marker patch tokens along the sequence dimension.
  3. Select marker-identity sinusoidal embeddings and repeat them for each patch.
  4. Add marker embeddings, prepend a CLS token, repeat spatial position
     embeddings for each marker, and add them to the token stream.

Notes:
  - This is a static candidate, not yet validated with runtime profiler evidence.
  - The source handles arbitrary marker ids and optional register/mask tokens;
    this sample keeps the core marker/patch/position fusion path explicit.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def kronos_marker_sincos_embedding(num_markers, embed_dim, device, dtype):
    marker_ids = torch.arange(num_markers, device=device, dtype=torch.float32)
    omega = torch.arange(embed_dim // 2, device=device, dtype=torch.float32)
    omega = 1.0 / (10000 ** (omega / (embed_dim / 2.0)))
    phase = marker_ids[:, None] * omega[None, :]
    emb = torch.cat((phase.sin(), phase.cos()), dim=1)
    return emb.to(dtype=dtype)


def kronos_marker_aware_patch_token_fusion(
    x,
    patch_proj,
    cls_token,
    pos_embed,
    marker_ids=None,
):
    """Functional core of KRONOS marker-aware token preparation.

    x: [batch, num_markers, height, width]
    """
    batch, num_markers, height, width = x.shape
    patch_tokens = []
    for marker_idx in range(num_markers):
        projected = patch_proj(x[:, marker_idx : marker_idx + 1])
        patch_tokens.append(projected.flatten(2).transpose(1, 2))
    tokens = torch.cat(patch_tokens, dim=1)
    num_patches = tokens.shape[1] // num_markers

    if marker_ids is None:
        marker_ids = torch.arange(num_markers, device=x.device).unsqueeze(0).repeat(batch, 1)
    marker_table = kronos_marker_sincos_embedding(
        int(marker_ids.max().item()) + 1,
        tokens.shape[-1],
        tokens.device,
        tokens.dtype,
    )
    marker_embed = marker_table[marker_ids]
    marker_embed = torch.repeat_interleave(marker_embed, num_patches, dim=1)
    tokens = tokens + marker_embed

    tokens = torch.cat((cls_token.expand(batch, -1, -1), tokens), dim=1)

    spatial_pos = pos_embed[:, 1:, :]
    side = int(math.sqrt(spatial_pos.shape[1]))
    target_side = int(math.sqrt(num_patches))
    if side != target_side:
        spatial_pos = F.interpolate(
            spatial_pos.reshape(1, side, side, -1).permute(0, 3, 1, 2),
            size=(target_side, target_side),
            mode="bicubic",
            align_corners=False,
        ).permute(0, 2, 3, 1).reshape(1, -1, tokens.shape[-1])
    pos = torch.cat((pos_embed[:, :1, :], spatial_pos.repeat(1, num_markers, 1)), dim=1)
    return tokens + pos


class Model(nn.Module):
    def __init__(self, patch_size, embed_dim, num_markers, image_size):
        super().__init__()
        self.patch_proj = nn.Conv2d(1, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        patches_per_side = image_size // patch_size
        self.pos_embed = nn.Parameter(torch.randn(1, patches_per_side * patches_per_side + 1, embed_dim))
        self.num_markers = num_markers

    def forward(self, x, marker_ids):
        return kronos_marker_aware_patch_token_fusion(
            x,
            self.patch_proj,
            self.cls_token,
            self.pos_embed,
            marker_ids,
        )


BATCH = 2
NUM_MARKERS = 10
IMAGE_SIZE = 224
PATCH_SIZE = 16
EMBED_DIM = 384


def get_inputs():
    torch.manual_seed(42)
    x = torch.randn(BATCH, NUM_MARKERS, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)
    marker_ids = torch.arange(NUM_MARKERS, dtype=torch.long).unsqueeze(0).repeat(BATCH, 1)
    return [x, marker_ids]


def get_init_inputs():
    return [PATCH_SIZE, EMBED_DIM, NUM_MARKERS, IMAGE_SIZE]
