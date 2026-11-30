"""
K2SightLiteImageFeatureTokenFusion - image token pooling, projection, and prefix merge.

From: repos/Anonymous-AC__K2Sight-Lite/model.py:Florence2VisionModelWithProjection.forward, Florence2ForConditionalGeneration._encode_image, _merge_input_ids_with_image_features

Core operation:
  1. Add learned 2D position embeddings to visual patch tokens.
  2. Build spatial-average, temporal-average, and last-frame image feature streams.
  3. Concatenate selected image token streams, project to the language hidden size, and layer-normalize.
  4. Prefix text embeddings and attention masks with image tokens for medical vision-language decoding.

Notes:
  - The DaViT vision tower and BART decoder are omitted; this sample starts from extracted image patch tokens.
  - The default source configuration uses spatial and temporal pooled image features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def k2sight_lite_image_feature_token_fusion(
    vision_tokens,
    task_prefix_embeds,
    image_projection,
    layer_norm_weight,
    layer_norm_bias,
    pos_x,
    pos_y,
    feature_sources,
    eps=1e-5,
):
    bsz, frames, num_tokens, channels = vision_tokens.shape
    side = int(num_tokens ** 0.5)
    if side * side != num_tokens:
        raise ValueError("vision token count must form a square grid")

    grid = vision_tokens.view(bsz * frames, side, side, channels)
    pos = torch.cat(
        [pos_x[:side].view(1, side, 1, -1).expand(bsz * frames, side, side, -1),
         pos_y[:side].view(1, 1, side, -1).expand(bsz * frames, side, side, -1)],
        dim=-1,
    )
    x = (grid + pos).view(bsz, frames, num_tokens, channels)

    feat_dict = {
        "spatial_avg_pool": x.mean(dim=2),
        "temporal_avg_pool": x.mean(dim=1),
        "last_frame": x[:, -1],
    }
    image_tokens = torch.cat([feat_dict[name] for name in feature_sources], dim=1)
    image_tokens = image_tokens @ image_projection
    image_tokens = F.layer_norm(image_tokens, (image_tokens.shape[-1],), layer_norm_weight, layer_norm_bias, eps=eps)

    image_attention_mask = torch.ones(bsz, image_tokens.shape[1], device=vision_tokens.device, dtype=vision_tokens.dtype)
    if task_prefix_embeds is None:
        return image_tokens, image_attention_mask

    task_prefix_mask = torch.ones(bsz, task_prefix_embeds.shape[1], device=vision_tokens.device, dtype=vision_tokens.dtype)
    inputs_embeds = torch.cat([image_tokens, task_prefix_embeds], dim=1)
    attention_mask = torch.cat([image_attention_mask, task_prefix_mask], dim=1)
    return inputs_embeds, attention_mask


class Model(nn.Module):
    def __init__(self, vision_dim=1024, text_dim=768, max_pos=32, feature_sources=("spatial_avg_pool", "temporal_avg_pool")):
        super().__init__()
        self.image_projection = nn.Parameter(torch.empty(vision_dim, text_dim))
        nn.init.normal_(self.image_projection, std=0.02)
        self.layer_norm = nn.LayerNorm(text_dim)
        self.pos_x = nn.Parameter(torch.randn(max_pos, vision_dim // 2) * 0.02)
        self.pos_y = nn.Parameter(torch.randn(max_pos, vision_dim // 2) * 0.02)
        self.feature_sources = tuple(feature_sources)

    def forward(self, vision_tokens, task_prefix_embeds):
        return k2sight_lite_image_feature_token_fusion(
            vision_tokens,
            task_prefix_embeds,
            self.image_projection,
            self.layer_norm.weight,
            self.layer_norm.bias,
            self.pos_x,
            self.pos_y,
            self.feature_sources,
            self.layer_norm.eps,
        )


B = 2
T = 1
N = 256
VISION_DIM = 1024
TEXT_DIM = 768
PREFIX = 12


def get_inputs():
    torch.manual_seed(42)
    vision_tokens = torch.randn(B, T, N, VISION_DIM)
    task_prefix_embeds = torch.randn(B, PREFIX, TEXT_DIM)
    return [vision_tokens, task_prefix_embeds]


def get_init_inputs():
    return [VISION_DIM, TEXT_DIM, 32, ("spatial_avg_pool", "temporal_avg_pool")]
