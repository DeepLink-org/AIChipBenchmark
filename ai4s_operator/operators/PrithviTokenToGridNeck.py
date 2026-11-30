"""
PrithviTokenToGridNeck - token-to-geospatial-grid upsampling neck from Prithvi-EO flood segmentation.

From:
  hls-foundation-os/geospatial_fm/geospatial_fm.py:ConvTransformerTokensToEmbeddingNeck
  native_prithvi_inference.py:ConvTransformerTokensToEmbeddingNeck

Core operation:
  1. Drop the cls token from ViT output tokens [B, 197, 768].
  2. Reshape patch tokens to a geospatial patch grid [B, 768, 14, 14].
  3. Run four 2x ConvTranspose2d upsampling stages arranged as fpn1/fpn2.
  4. Apply channel-wise LayerNorm in NHWC layout and GELU between the paired transpose convolutions.

Why this is an AI4S/fusion candidate:
  - The operation bridges Prithvi's EO patch-token representation and dense 224x224 geospatial segmentation grid.
  - It mixes layout transforms, normalization, activation, and large feature-map transposed convolutions.
  - The official model uses it on the real inference path and profiler evidence shows it is a top non-backbone hotspot.

Notes:
  - This standalone sample uses random weights and inputs with production Prithvi-EO shapes.
  - No timm/mmcv/mmseg dependency is required; only torch is used.
  - The module returns a tensor instead of a one-element tuple to keep the extracted operator focused.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


BATCH = 1
SEQ_LEN = 197
EMBED_DIM = 768
HP = 14
WP = 14
OUT_H = 224
OUT_W = 224


def _norm2d(x, weight, bias):
    """LayerNorm over channel dimension using the official NHWC transform."""
    x = x.permute(0, 2, 3, 1)
    x = F.layer_norm(x, (x.shape[-1],), weight, bias)
    return x.permute(0, 3, 1, 2).contiguous()


def prithvi_token_to_grid_neck(
    tokens,
    fpn1_0_w,
    fpn1_0_b,
    fpn1_ln_w,
    fpn1_ln_b,
    fpn1_3_w,
    fpn1_3_b,
    fpn2_0_w,
    fpn2_0_b,
    fpn2_ln_w,
    fpn2_ln_b,
    fpn2_3_w,
    fpn2_3_b,
):
    """Functional core with explicit tensors and no self dependency."""
    x = tokens[:, 1:, :]
    x = x.permute(0, 2, 1).reshape(tokens.shape[0], EMBED_DIM, HP, WP)

    x = F.conv_transpose2d(x, fpn1_0_w, fpn1_0_b, stride=2)
    x = _norm2d(x, fpn1_ln_w, fpn1_ln_b)
    x = F.gelu(x)
    x = F.conv_transpose2d(x, fpn1_3_w, fpn1_3_b, stride=2)

    x = F.conv_transpose2d(x, fpn2_0_w, fpn2_0_b, stride=2)
    x = _norm2d(x, fpn2_ln_w, fpn2_ln_b)
    x = F.gelu(x)
    x = F.conv_transpose2d(x, fpn2_3_w, fpn2_3_b, stride=2)
    return x.reshape(tokens.shape[0], EMBED_DIM, OUT_H, OUT_W)


class Model(nn.Module):
    def __init__(self, embed_dim=EMBED_DIM):
        super().__init__()
        self.fpn1_0_w = nn.Parameter(torch.randn(embed_dim, embed_dim, 2, 2) * 0.02)
        self.fpn1_0_b = nn.Parameter(torch.randn(embed_dim) * 0.02)
        self.fpn1_ln_w = nn.Parameter(torch.ones(embed_dim))
        self.fpn1_ln_b = nn.Parameter(torch.zeros(embed_dim))
        self.fpn1_3_w = nn.Parameter(torch.randn(embed_dim, embed_dim, 2, 2) * 0.02)
        self.fpn1_3_b = nn.Parameter(torch.randn(embed_dim) * 0.02)

        self.fpn2_0_w = nn.Parameter(torch.randn(embed_dim, embed_dim, 2, 2) * 0.02)
        self.fpn2_0_b = nn.Parameter(torch.randn(embed_dim) * 0.02)
        self.fpn2_ln_w = nn.Parameter(torch.ones(embed_dim))
        self.fpn2_ln_b = nn.Parameter(torch.zeros(embed_dim))
        self.fpn2_3_w = nn.Parameter(torch.randn(embed_dim, embed_dim, 2, 2) * 0.02)
        self.fpn2_3_b = nn.Parameter(torch.randn(embed_dim) * 0.02)

    def forward(self, tokens):
        return prithvi_token_to_grid_neck(
            tokens,
            self.fpn1_0_w,
            self.fpn1_0_b,
            self.fpn1_ln_w,
            self.fpn1_ln_b,
            self.fpn1_3_w,
            self.fpn1_3_b,
            self.fpn2_0_w,
            self.fpn2_0_b,
            self.fpn2_ln_w,
            self.fpn2_ln_b,
            self.fpn2_3_w,
            self.fpn2_3_b,
        )


def get_inputs():
    """Inputs for Model.forward(...)."""
    torch.manual_seed(42)
    return [torch.randn(BATCH, SEQ_LEN, EMBED_DIM)]


def get_init_inputs():
    """Positional inputs for Model(...)."""
    return [EMBED_DIM]


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Model(*get_init_inputs()).to(device).eval()
    inputs = [x.to(device) for x in get_inputs()]
    with torch.inference_mode():
        out = model(*inputs)
    print("output", tuple(out.shape), out.dtype, out.device)
