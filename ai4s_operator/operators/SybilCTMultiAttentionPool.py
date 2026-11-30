"""
SybilCTMultiAttentionPool - CT slice/spatial multi-branch attention pooling.

From: repos/Lab-Rasool__sybil/modeling_sybil.py:Simple_AttentionPool_MultiImg, Simple_AttentionPool, Conv1d_AttnPool, MultiAttentionPool

Core operation:
  1. Attention-pool each CT slice over spatial positions.
  2. Attention-pool the resulting slice sequence over volume depth.
  3. In parallel, max-pool each slice spatially, run 1D convolution across slices, then attention-pool over depth.
  4. Fuse attention and max-pooling pathways into CT volume-level hidden states.

Notes:
  - The classifier and DICOM preprocessing are omitted; this sample isolates the pooling fusion path.
  - Source defaults use 512 channels and an 11-wide temporal convolution kernel.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _spatial_attention_pool(x, attention_weight, attention_bias):
    bsz, channels, slices, width, height = x.shape
    x_flat = x.permute(0, 2, 1, 3, 4).contiguous().view(bsz * slices, channels, width * height)
    scores = F.linear(x_flat.transpose(1, 2), attention_weight, attention_bias).transpose(1, 2)
    log_attention = F.log_softmax(scores, dim=-1).view(bsz, slices, width * height)
    attention = F.softmax(scores, dim=-1)
    pooled = (x_flat * attention).sum(dim=-1)
    multi_image_hidden = pooled.view(bsz, slices, channels).permute(0, 2, 1).contiguous()
    return multi_image_hidden, log_attention


def _volume_attention_pool(x, attention_weight, attention_bias):
    bsz = x.shape[0]
    x = x.view(*x.size()[:2], -1)
    scores = F.linear(x.transpose(1, 2), attention_weight, attention_bias).transpose(1, 2)
    log_attention = F.log_softmax(scores, dim=-1).view(bsz, -1)
    attention = F.softmax(scores, dim=-1)
    hidden = (x * attention).sum(dim=-1)
    return hidden, log_attention


def sybil_ct_multi_attention_pool(
    ct_features,
    image_attention_weight,
    image_attention_bias,
    volume_attention_weight,
    volume_attention_bias,
    conv1d_weight,
    multi_img_hidden_fc_weight,
    multi_img_hidden_fc_bias,
    hidden_fc_weight,
    hidden_fc_bias,
):
    image_hidden_1, image_attention_1 = _spatial_attention_pool(
        ct_features, image_attention_weight, image_attention_bias
    )
    volume_hidden_1, volume_attention_1 = _volume_attention_pool(
        image_hidden_1, volume_attention_weight, volume_attention_bias
    )

    image_hidden_2 = ct_features.view(*ct_features.size()[:3], -1).max(dim=-1).values
    convolved = F.conv1d(image_hidden_2, conv1d_weight, bias=None, stride=1, padding=conv1d_weight.shape[-1] // 2)
    volume_hidden_2, volume_attention_2 = _volume_attention_pool(
        convolved, volume_attention_weight, volume_attention_bias
    )

    maxpool_hidden = ct_features.view(ct_features.shape[0], ct_features.shape[1], -1).max(dim=-1).values

    multi_image_hidden = torch.cat([image_hidden_1, image_hidden_2], dim=-2)
    multi_image_hidden = F.linear(
        multi_image_hidden.permute(0, 2, 1).contiguous(),
        multi_img_hidden_fc_weight,
        multi_img_hidden_fc_bias,
    ).permute(0, 2, 1).contiguous()

    hidden = torch.cat([volume_hidden_1, volume_hidden_2, maxpool_hidden], dim=-1)
    hidden = F.linear(hidden, hidden_fc_weight, hidden_fc_bias)
    return hidden, multi_image_hidden, image_attention_1, volume_attention_1, volume_attention_2


class Model(nn.Module):
    def __init__(self, channels=512, conv_kernel_size=11):
        super().__init__()
        self.image_attention_fc = nn.Linear(channels, 1)
        self.volume_attention_fc = nn.Linear(channels, 1)
        self.conv1d = nn.Conv1d(channels, channels, kernel_size=conv_kernel_size, stride=1, padding=conv_kernel_size // 2, bias=False)
        self.multi_img_hidden_fc = nn.Linear(2 * channels, channels)
        self.hidden_fc = nn.Linear(3 * channels, channels)

    def forward(self, ct_features):
        return sybil_ct_multi_attention_pool(
            ct_features,
            self.image_attention_fc.weight,
            self.image_attention_fc.bias,
            self.volume_attention_fc.weight,
            self.volume_attention_fc.bias,
            self.conv1d.weight,
            self.multi_img_hidden_fc.weight,
            self.multi_img_hidden_fc.bias,
            self.hidden_fc.weight,
            self.hidden_fc.bias,
        )


B = 1
C = 512
T = 16
W = 7
H = 7


def get_inputs():
    torch.manual_seed(42)
    return [torch.randn(B, C, T, W, H)]


def get_init_inputs():
    return [C, 11]
