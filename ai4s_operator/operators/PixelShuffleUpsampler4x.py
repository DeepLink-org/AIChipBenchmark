"""
PixelShuffleUpsampler4x - two-stage 4x EDSR upsampler for latent wind-field features.

From: /opt/conda/envs/edsr/lib/python3.10/site-packages/super_image/modeling_utils.py:Upsampler

Core operation:
  1. 3x3 convolution expands 64 channels to 256 channels.
  2. PixelShuffle(2) converts channels into a 2x spatial upsample.
  3. Repeat convolution and PixelShuffle(2) to reach 4x spatial resolution.

Notes:
  - BatchNorm and activation branches are removed because the EDSR-DSC tail uses bn=False and act=False.
  - This mirrors scale=4, the power-of-two branch in the source Upsampler.
  - The input shape is the real latent weather-grid shape before the model tail: [1, 64, 40, 40].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def pixel_shuffle_upsampler_4x(
    x,
    conv1_weight,
    conv1_bias,
    conv2_weight,
    conv2_bias,
):
    """Functional core with explicit tensor parameters."""
    x = F.conv2d(x, conv1_weight, conv1_bias, padding=1)
    x = F.pixel_shuffle(x, 2)
    x = F.conv2d(x, conv2_weight, conv2_bias, padding=1)
    x = F.pixel_shuffle(x, 2)
    return x


class Model(nn.Module):
    def __init__(self, channels, kernel_size, scale):
        super().__init__()
        if scale != 4:
            raise ValueError("This extracted operator mirrors the EDSR-DSC scale=4 branch only.")
        expanded = 4 * channels
        self.conv1_weight = nn.Parameter(torch.empty(expanded, channels, kernel_size, kernel_size))
        self.conv1_bias = nn.Parameter(torch.empty(expanded))
        self.conv2_weight = nn.Parameter(torch.empty(expanded, channels, kernel_size, kernel_size))
        self.conv2_bias = nn.Parameter(torch.empty(expanded))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.conv1_weight, a=5 ** 0.5)
        nn.init.zeros_(self.conv1_bias)
        nn.init.kaiming_uniform_(self.conv2_weight, a=5 ** 0.5)
        nn.init.zeros_(self.conv2_bias)

    def forward(self, x):
        return pixel_shuffle_upsampler_4x(
            x,
            self.conv1_weight,
            self.conv1_bias,
            self.conv2_weight,
            self.conv2_bias,
        )


B = 1
C = 64
H = 40
W = 40
KERNEL_SIZE = 3
SCALE = 4


def get_inputs():
    """Return tensors passed to Model.forward(...)."""
    torch.manual_seed(42)
    return [torch.randn(B, C, H, W)]


def get_init_inputs():
    """Return positional args for Model(...)."""
    return [C, KERNEL_SIZE, SCALE]
