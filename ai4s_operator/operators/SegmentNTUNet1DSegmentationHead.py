"""
SegmentNTUNet1DSegmentationHead - 1D U-Net segmentation head over nucleotide
token embeddings.

Static source:
  repos/InstaDeepAI__segment_nt/modeling_segment_nt.py:
  DownSample1D, UpSample1D, FinalConv1D, UNET1DSegmentationHead.forward

Core operation:
  1. Repeated Conv1d + SiLU downsampling blocks with AvgPool.
  2. ConvTranspose1d + nearest upsampling blocks.
  3. Skip-add hidden states from down path.
  4. Final Conv1d head to per-base segmentation logits.

Notes:
  - Static candidate only; not yet validated with runtime profiler evidence.
  - Source default output_channels_list is (64, 128, 256); config hidden_size is
    1024 for SegmentNT.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def segment_nt_unet_1d_head(
    x,
    down_blocks,
    up_blocks,
    final_block,
):
    """Functional core using module lists for convolution weights."""
    hiddens = []
    for conv_layers in down_blocks:
        for conv in conv_layers:
            x = F.silu(conv(x))
        hidden = x
        x = F.avg_pool1d(hidden, kernel_size=2, stride=2)
        hiddens.append(hidden)

    for conv_layers, hidden in zip(up_blocks, reversed(hiddens)):
        for conv in conv_layers:
            x = F.silu(conv(x))
        x = F.interpolate(x, size=2 * x.shape[2], mode="nearest")
        x = x + hidden

    for i, conv in enumerate(final_block):
        x = conv(x)
        if i < len(final_block) - 1:
            x = F.silu(x)
    return x


class Model(nn.Module):
    def __init__(self, embed_dim=1024, num_classes=3, channels=(64, 128, 256), layers_per_block=2):
        super().__init__()
        down_in = (embed_dim,) + tuple(channels[:-1])
        self.down_blocks = nn.ModuleList()
        for in_ch, out_ch in zip(down_in, channels):
            layers = [nn.Conv1d(in_ch, out_ch, kernel_size=3, padding="same")]
            layers.extend(nn.Conv1d(out_ch, out_ch, kernel_size=3, padding="same") for _ in range(layers_per_block - 1))
            self.down_blocks.append(nn.ModuleList(layers))

        rev = tuple(reversed(channels))
        up_in = (channels[-1],) + rev
        up_out = rev
        self.up_blocks = nn.ModuleList()
        for in_ch, out_ch in zip(up_in, up_out):
            layers = [nn.ConvTranspose1d(in_ch, out_ch, kernel_size=3, stride=1, padding=1)]
            layers.extend(nn.ConvTranspose1d(out_ch, out_ch, kernel_size=3, stride=1, padding=1) for _ in range(layers_per_block - 1))
            self.up_blocks.append(nn.ModuleList(layers))

        final_layers = [nn.Conv1d(channels[0], num_classes * 2, kernel_size=3, padding="same")]
        final_layers.extend(nn.Conv1d(num_classes * 2, num_classes * 2, kernel_size=3, padding="same") for _ in range(layers_per_block - 1))
        self.final_block = nn.ModuleList(final_layers)

    def forward(self, x):
        return segment_nt_unet_1d_head(x, self.down_blocks, self.up_blocks, self.final_block)


BATCH = 1
EMBED_DIM = 1024
SEQ_LEN = 512
NUM_CLASSES = 3


def get_inputs():
    torch.manual_seed(42)
    return [torch.randn(BATCH, EMBED_DIM, SEQ_LEN)]


def get_init_inputs():
    return [EMBED_DIM, NUM_CLASSES, (64, 128, 256), 2]
