"""
EmbeddingAddGroupNormSiLU - StormCast UNetBlock embedding add plus GroupNormSiLU.

From: physicsnemo/nn/module/unet_layers.py:UNetBlock

Core operation:
  1. Linear projection of embedding: [B, emb_channels] -> [B, C]
  2. Reshape projected embedding to [B, C, 1, 1]
  3. Add projected embedding to feature map
  4. GroupNorm inference path
  5. Apply SiLU activation

Notes:
  - Extracts the adaptive_scale=False path used by StormCast-V1 SongUNet:
    x = self.norm1(x.add_(params)), where norm1 has act="silu".
  - Replaces physicsnemo Linear and GroupNorm wrappers with torch operations.
  - Replaces einops.rearrange with reshape.
  - Drops _validate_amp, NVTX annotations, and module wrapper checks.
  - StormCast-V1 uses model_channels=128, channel_mult_emb default 4, so
    emb_channels=512. The default benchmark uses the full-resolution
    [1, 128, 512, 640] block shape.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# Helper functions
# ==========================================

def _group_norm_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int,
    eps: float,
) -> torch.Tensor:
    b, c, h, w = x.shape
    x = x.reshape(b, num_groups, c // num_groups, h, w)

    mean = x.mean(dim=[2, 3, 4], keepdim=True)
    var = x.var(dim=[2, 3, 4], keepdim=True)

    x = (x - mean) * (var + eps).rsqrt()
    x = x.reshape(b, c, h, w)

    x = x * weight.reshape(1, c, 1, 1) + bias.reshape(1, c, 1, 1)
    x = F.silu(x)
    return x


# ==========================================
# Core EmbeddingAddGroupNormSiLU operator (explicit tensors)
# ==========================================

def embedding_add_group_norm_silu(
    x: torch.Tensor,
    emb: torch.Tensor,
    affine_weight: torch.Tensor,
    affine_bias: torch.Tensor,
    gn_weight: torch.Tensor,
    gn_bias: torch.Tensor,
    num_groups: int,
    eps: float,
) -> torch.Tensor:
    """
    UNetBlock adaptive_scale=False embedding injection plus GroupNormSiLU.

    Args:
        x: [B, C, H, W] feature map after conv0
        emb: [B, emb_channels] timestep/noise embedding
        affine_weight: [C, emb_channels] Linear weight
        affine_bias: [C] Linear bias
        gn_weight: [C] GroupNorm affine scale
        gn_bias: [C] GroupNorm affine bias
        num_groups: number of groups for GroupNorm
        eps: normalization epsilon

    Returns:
        [B, C, H, W] tensor after embedding add, GroupNorm, and SiLU
    """
    params = F.linear(emb, affine_weight, affine_bias)
    params = params.unsqueeze(2).unsqueeze(3)
    if params.dtype != x.dtype:
        params = params.to(x.dtype)

    x = x.add_(params)
    x = _group_norm_silu(
        x=x,
        weight=gn_weight,
        bias=gn_bias,
        num_groups=num_groups,
        eps=eps,
    )
    return x


# ==========================================
# Model wrapper for end-to-end testing
# ==========================================

class Model(nn.Module):
    def __init__(
        self,
        num_channels: int = 128,
        emb_channels: int = 512,
        num_groups: int = 32,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.num_channels = num_channels
        self.emb_channels = emb_channels
        self.num_groups = num_groups
        self.eps = eps

        self.affine = nn.Linear(emb_channels, num_channels)
        self.gn_weight = nn.Parameter(torch.ones(num_channels))
        self.gn_bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        return embedding_add_group_norm_silu(
            x=x,
            emb=emb,
            affine_weight=self.affine.weight,
            affine_bias=self.affine.bias,
            gn_weight=self.gn_weight,
            gn_bias=self.gn_bias,
            num_groups=self.num_groups,
            eps=self.eps,
        )


# ==========================================
# Hyperparameters & Data Generation
# ==========================================

B = 1
CHANNELS = 128      # StormCast-V1 model_channels at full resolution
EMB_CHANNELS = 512  # model_channels * channel_mult_emb = 128 * 4
GROUPS = 32         # physicsnemo _compute_groupnorm_groups(128)
EPS = 1e-6          # SongUNet block_kwargs eps
H = 512             # StormCast-V1 local_img_size[0]
W = 640             # StormCast-V1 local_img_size[1]


def get_inputs():
    torch.manual_seed(42)
    x = torch.randn(B, CHANNELS, H, W)
    emb = torch.randn(B, EMB_CHANNELS)
    return [x, emb]


def get_init_inputs():
    return [CHANNELS, EMB_CHANNELS, GROUPS, EPS]
