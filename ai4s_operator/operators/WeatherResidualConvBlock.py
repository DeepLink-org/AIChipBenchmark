"""
WeatherResidualConvBlock - EDSR residual block used on latent wind-field features.

From: /opt/conda/envs/edsr/lib/python3.10/site-packages/super_image/models/edsr/modeling_edsr.py:ResBlock

Core operation:
  1. 3x3 convolution on 64-channel 40x40 latent weather grid.
  2. In-place ReLU equivalent.
  3. 3x3 convolution, residual scaling, and skip add.

Notes:
  - BatchNorm branches are removed because the loaded EDSR-DSC config uses bn=False.
  - res_scale is 1 in config.json, but kept explicit to mirror the source operator.
  - The input shape is from the profiled NetCDF sample after the model head: [1, 64, 40, 40].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def weather_residual_conv_block(
    x,
    conv1_weight,
    conv1_bias,
    conv2_weight,
    conv2_bias,
    res_scale,
):
    """Functional core with all learned tensors passed explicitly."""
    residual = F.conv2d(x, conv1_weight, conv1_bias, padding=1)
    residual = F.relu(residual, inplace=False)
    residual = F.conv2d(residual, conv2_weight, conv2_bias, padding=1)
    residual = residual * res_scale
    return residual + x


class Model(nn.Module):
    def __init__(self, channels, kernel_size, res_scale):
        super().__init__()
        self.conv1_weight = nn.Parameter(torch.empty(channels, channels, kernel_size, kernel_size))
        self.conv1_bias = nn.Parameter(torch.empty(channels))
        self.conv2_weight = nn.Parameter(torch.empty(channels, channels, kernel_size, kernel_size))
        self.conv2_bias = nn.Parameter(torch.empty(channels))
        self.res_scale = float(res_scale)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.conv1_weight, a=5 ** 0.5)
        nn.init.zeros_(self.conv1_bias)
        nn.init.kaiming_uniform_(self.conv2_weight, a=5 ** 0.5)
        nn.init.zeros_(self.conv2_bias)

    def forward(self, x):
        return weather_residual_conv_block(
            x,
            self.conv1_weight,
            self.conv1_bias,
            self.conv2_weight,
            self.conv2_bias,
            self.res_scale,
        )


B = 1
C = 64
H = 40
W = 40
KERNEL_SIZE = 3
RES_SCALE = 1.0


def get_inputs():
    """Return tensors passed to Model.forward(...)."""
    torch.manual_seed(42)
    return [torch.randn(B, C, H, W)]


def get_init_inputs():
    """Return positional args for Model(...)."""
    return [C, KERNEL_SIZE, RES_SCALE]
