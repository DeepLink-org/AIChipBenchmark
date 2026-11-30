"""
GroupNormSiLU - physicsnemo GroupNorm inference path with SiLU activation.

From: physicsnemo/nn/module/group_norm.py:GroupNorm

Core operation:
  1. Reshape [B, C, H, W] into [B, G, C/G, H, W]
  2. Reduce mean and variance over each group
  3. Normalize with rsqrt(var + eps)
  4. Apply affine weight and bias
  5. Apply SiLU activation

Notes:
  - Extracts the eval/inference path used by physicsnemo GroupNorm when
    UNetBlock passes act="silu".
  - Replaces einops.rearrange with reshape.
  - Drops _validate_amp and dtype conversion wrappers.
  - StormCast-V1 SongUNet uses eps=1e-6, 32 groups, model_channels=128, and
    full-resolution tensors [1, 128, 512, 640] in the largest repeated blocks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# Core GroupNormSiLU operator (explicit tensors)
# ==========================================

def group_norm_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int,
    eps: float,
) -> torch.Tensor:
    """
    Physicsnemo GroupNorm eval path followed by SiLU.

    Args:
        x: [B, C, H, W] input tensor
        weight: [C] affine scale
        bias: [C] affine bias
        num_groups: number of groups for GroupNorm
        eps: normalization epsilon

    Returns:
        [B, C, H, W] normalized and activated tensor
    """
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
# Model wrapper for end-to-end testing
# ==========================================

class Model(nn.Module):
    def __init__(
        self,
        num_channels: int = 128,
        num_groups: int = 32,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return group_norm_silu(
            x=x,
            weight=self.weight,
            bias=self.bias,
            num_groups=self.num_groups,
            eps=self.eps,
        )


# ==========================================
# Hyperparameters & Data Generation
# ==========================================

B = 1
CHANNELS = 128      # StormCast-V1 model_channels at full resolution
GROUPS = 32         # physicsnemo _compute_groupnorm_groups(128)
EPS = 1e-6          # SongUNet block_kwargs eps
H = 512             # StormCast-V1 local_img_size[0]
W = 640             # StormCast-V1 local_img_size[1]


def get_inputs():
    torch.manual_seed(42)
    x = torch.randn(B, CHANNELS, H, W)
    return [x]


def get_init_inputs():
    return [CHANNELS, GROUPS, EPS]
