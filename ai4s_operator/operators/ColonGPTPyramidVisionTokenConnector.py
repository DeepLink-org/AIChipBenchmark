"""
ColonGPTPyramidVisionTokenConnector - multigranularity visual-token connector
used before inserting colonoscopy image features into the language model stream.

Static source:
  repos/ai4colonoscopy__ColonGPT/modeling_colongpt_phi.py:
  PPC.forward, MultigranularityAdapter.forward, ColongptMetaForCausalLM.encode_images

Core operation:
  1. Project SigLIP patch tokens from mm_hidden_size to Phi hidden_size.
  2. Reshape the square patch sequence to a 2D feature map.
  3. Apply pyramid adaptive pooling at 14x14, 7x7, and 1x1 granularities.
  4. Concatenate pooled token grids and project them back to hidden_size.

Notes:
  - This is a static candidate, not yet validated with runtime profiler evidence.
  - The source configuration uses mm_hidden_size=1152, hidden_size=2048,
    and mm_projector_type="ppc_14_7_1".
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def colongpt_pyramid_vision_token_connector(tokens, token_proj, conv, output_proj, pyramid_shapes):
    """Functional core for the ColonGPT PPC projector.

    tokens: [batch, num_patches, mm_hidden_size], where num_patches is square.
    """
    tokens = tokens.to(token_proj.weight.dtype)
    tokens = F.gelu(token_proj(tokens))
    batch, num_tokens, channels = tokens.shape
    patch_size = int(num_tokens ** 0.5)
    if patch_size * patch_size != num_tokens:
        raise ValueError("ColonGPT PPC expects a square patch-token grid.")

    spatial_tokens = tokens.permute(0, 2, 1).reshape(batch, channels, patch_size, patch_size)
    spatial_tokens_list = []
    for idx, shape in enumerate(pyramid_shapes):
        pooled = F.adaptive_avg_pool2d(spatial_tokens, shape)
        if idx < len(pyramid_shapes) - 1:
            pooled = conv(pooled)
        pooled = pooled.flatten(2).transpose(1, 2)
        spatial_tokens_list.append(pooled)

    concat_tokens = torch.cat(spatial_tokens_list, dim=1)
    return output_proj(concat_tokens)


class Model(nn.Module):
    def __init__(self, mm_hidden_size, hidden_size, pyramid_shapes):
        super().__init__()
        self.pyramid_shapes = pyramid_shapes
        self.token_proj = nn.Linear(mm_hidden_size, hidden_size)
        self.conv = nn.Conv2d(hidden_size, hidden_size, 3, 1, 1, bias=True)
        self.output_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, tokens):
        return colongpt_pyramid_vision_token_connector(
            tokens,
            self.token_proj,
            self.conv,
            self.output_proj,
            self.pyramid_shapes,
        )


MM_HIDDEN_SIZE = 1152
HIDDEN_SIZE = 2048
PATCH_SIDE = 14
PYRAMID_SHAPES = [(14, 14), (7, 7), (1, 1)]


def get_inputs():
    torch.manual_seed(42)
    return [torch.randn(1, PATCH_SIDE * PATCH_SIDE, MM_HIDDEN_SIZE, dtype=torch.bfloat16)]


def get_init_inputs():
    return [MM_HIDDEN_SIZE, HIDDEN_SIZE, PYRAMID_SHAPES]
