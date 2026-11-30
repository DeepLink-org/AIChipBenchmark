"""
TemporalPatchEmbedAddPos - Prithvi temporal HLS patch embedding and token setup.

From: prithvi_eo_1_0_100m_multi_temporal_crop_classification/native_prithvi_crop_inference.py:
      PatchEmbed and TemporalViTEncoder.forward token setup

Core operation:
  1. 3D patch projection over HLS bands, time, height and width.
  2. Flatten temporal-spatial patches to tokens.
  3. Add fixed position embedding and prepend the class token.

Notes:
  - Transformer blocks are excluded; this sample isolates the temporal geospatial
    patchification front end that is actually executed by the model.
  - Position embedding values are represented by a shape-matched buffer.
  - Uses the real profiled Prithvi crop-classification input shape.
"""

import torch
import torch.nn as nn


BATCH = 1
IN_CHANS = 6
NUM_FRAMES = 3
IMG_SIZE = 224
PATCH_SIZE = 16
EMBED_DIM = 768
SEQ_LEN = NUM_FRAMES * (IMG_SIZE // PATCH_SIZE) * (IMG_SIZE // PATCH_SIZE) + 1


def temporal_patch_embed_add_pos(x, proj_weight, proj_bias, pos_embed, cls_token):
    x = torch.conv3d(
        x,
        proj_weight,
        proj_bias,
        stride=(1, 16, 16),
    )
    x = x.flatten(2).transpose(1, 2)
    x = x + pos_embed[:, 1:, :]
    cls = cls_token + pos_embed[:, :1, :]
    cls = cls.expand(x.shape[0], -1, -1)
    return torch.cat((cls, x), dim=1)


class Model(nn.Module):
    def __init__(self, in_chans, embed_dim, num_frames, img_size, patch_size):
        super().__init__()
        self.proj_weight = nn.Parameter(
            torch.randn(embed_dim, in_chans, 1, patch_size, patch_size) * 0.02
        )
        self.proj_bias = nn.Parameter(torch.zeros(embed_dim))
        num_patches = num_frames * (img_size // patch_size) * (img_size // patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim) * 0.02)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

    def forward(self, x):
        return temporal_patch_embed_add_pos(
            x,
            self.proj_weight,
            self.proj_bias,
            self.pos_embed,
            self.cls_token,
        )


def get_inputs():
    """Inputs for Model.forward(...)."""
    torch.manual_seed(42)
    return [torch.randn(BATCH, IN_CHANS, NUM_FRAMES, IMG_SIZE, IMG_SIZE)]


def get_init_inputs():
    """Positional inputs for Model(...)."""
    return [IN_CHANS, EMBED_DIM, NUM_FRAMES, IMG_SIZE, PATCH_SIZE]
