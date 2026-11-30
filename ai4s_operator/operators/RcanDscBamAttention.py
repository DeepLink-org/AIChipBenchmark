"""
RcanDscBamAttention - channel and spatial attention gate used by RCAN-DSC.

From:
  src/super_image/models/rcan/modeling_rcan.py:RcanDscBamBlock
  src/super_image/models/rcan/modeling_rcan.py:RcanDscChannelAttention
  src/super_image/modeling_utils.py:SpatialAttention

Core operation:
  1. Compute a channel gate with adaptive average pooling, 1x1 conv, PReLU,
     1x1 conv, and sigmoid.
  2. Compute a spatial gate with channelwise max reduction, 7x7 conv, and
     sigmoid.
  3. Broadcast-multiply channel gate, spatial gate, and the input feature map.

Notes:
  - Extracted from a real RCAN-DSC wind downscaling forward pass.
  - Uses the real internal production feature shape [1, 64, 40, 40].
  - Keeps only the executed BAM attention branch; RGB mean-shift, residual
    group scaffolding, checkpoint loading, and surrounding convolutions are
    intentionally removed.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def rcan_dsc_bam_attention(x, fc1_weight, prelu_weight, fc2_weight, spatial_weight):
    """Functional RCAN-DSC BAM attention core."""
    channel_gate = F.adaptive_avg_pool2d(x, 1)
    channel_gate = F.conv2d(channel_gate, fc1_weight)
    channel_gate = F.prelu(channel_gate, prelu_weight)
    channel_gate = F.conv2d(channel_gate, fc2_weight)
    channel_gate = torch.sigmoid(channel_gate)

    spatial_gate, _ = torch.max(x, dim=1, keepdim=True)
    spatial_gate = F.conv2d(spatial_gate, spatial_weight, padding=3)
    spatial_gate = torch.sigmoid(spatial_gate)

    return channel_gate.mul(spatial_gate) * x


class Model(nn.Module):
    def __init__(self, in_planes, reduction):
        super().__init__()
        hidden = in_planes // reduction
        self.fc1_weight = nn.Parameter(torch.empty(hidden, in_planes, 1, 1))
        self.prelu_weight = nn.Parameter(torch.empty(1))
        self.fc2_weight = nn.Parameter(torch.empty(in_planes, hidden, 1, 1))
        self.spatial_weight = nn.Parameter(torch.empty(1, 1, 7, 7))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.fc1_weight, a=5**0.5)
        nn.init.constant_(self.prelu_weight, 0.25)
        nn.init.kaiming_uniform_(self.fc2_weight, a=5**0.5)
        nn.init.kaiming_uniform_(self.spatial_weight, a=5**0.5)

    def forward(self, x):
        return rcan_dsc_bam_attention(
            x,
            self.fc1_weight,
            self.prelu_weight,
            self.fc2_weight,
            self.spatial_weight,
        )


B = 1
C = 64
H = 40
W = 40
REDUCTION = 16


def get_inputs():
    torch.manual_seed(42)
    return [torch.randn(B, C, H, W)]


def get_init_inputs():
    return [C, REDUCTION]
