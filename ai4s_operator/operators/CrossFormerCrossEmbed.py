"""
CrossFormerCrossEmbed - WXFormer multi-scale convolutional patch embedding.

From: credit/models/crossformer.py:CrossEmbedLayer
Model: NSF NCAR CREDIT WXFormer (CrossFormer), 6-hour ERA5 forecaster.
Profile: torch.profiler on a real predict step (model_predict.yml). The stage-0
         instance below is the single largest individual operator in the
         forward pass (~23.3% of GPU time) - the multi-scale convolution over
         the full-resolution, multi-variable input dominates.

Core operation:
  1. run N parallel strided Conv2d over the same input, each with a different
     kernel size (4, 8, 16, 32) but the same stride (2) and "same"-style
     padding (kernel - stride)//2, producing feature maps that all share the
     downsampled spatial size.
  2. concatenate the N feature maps along the channel dim.
  Channel split across scales: dim_scales = [dim_out/2, dim_out/4, ..., rest],
  so the larger kernels get fewer channels.

Notes:
  - torch-only; the source is already torch except for `torch.cat`.
  - Stage-0 input is the model state AFTER boundary padding (mirror/circular,
    pad_lon=pad_lat=80): [1, 74, 640, 1280] -> padded [1, 74, 800, 1440].
    74 = channels*levels + surface + input_only = 4*16 + 7 + 3.
  - use_spectral_norm is False at runtime (parser default) -> spectral_norm
    reparametrization on the convs is dropped.
  - reason_for_inclusion: profiler Top-1 single op. AI4S characteristics: the
    input is a multi-variable [vars*levels + surface + forcing, lat, lon] state
    on a large global grid; multi-kernel conv tokenizer is a CrossFormer-
    specific embedding rather than a standard single-kernel patchify.

Real production configs (dim_in, dim_out, kernel_sizes, stride), with the input
feature map [1, dim_in, H, W] each stage sees:
  stage0: ( 74,  128, [4,8,16,32], 2)  H,W = 800, 1440   <- default (hotspot)
  stage1: (128,  256, [2,4],       2)  H,W = 400, 720
  stage2: (256,  512, [2,4],       2)  H,W = 200, 360
  stage3: (512, 1024, [2,4],       2)  H,W = 100, 180
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# Helper: channel split across scales (from CrossEmbedLayer.__init__)
# ==========================================
def _dim_scales(dim_out, num_scales):
    scales = [int(dim_out / (2**i)) for i in range(1, num_scales)]
    scales = [*scales, dim_out - sum(scales)]
    return scales


# ==========================================
# Core multi-scale cross-embedding (explicit tensors)
# ==========================================
def cross_embed(x, weights, biases, stride, paddings):
    """
    Args:
        x:        [B, dim_in, H, W]
        weights:  list of conv weights, weights[i] = [dim_scale_i, dim_in, k_i, k_i]
        biases:   list of conv biases,  biases[i]  = [dim_scale_i]
        stride:   int, shared conv stride
        paddings: list of int, paddings[i] = (k_i - stride)//2
    Returns:
        [B, sum(dim_scale_i), H//stride, W//stride]
    """
    fmaps = [
        F.conv2d(x, w, b, stride=stride, padding=p)
        for w, b, p in zip(weights, biases, paddings)
    ]
    return torch.cat(fmaps, dim=1)


# ==========================================
# Model wrapper for end-to-end testing
# ==========================================
class Model(nn.Module):
    def __init__(
        self,
        dim_in: int = 74,
        dim_out: int = 128,
        kernel_sizes: tuple = (4, 8, 16, 32),
        stride: int = 2,
    ):
        super().__init__()
        kernel_sizes = sorted(kernel_sizes)
        dim_scales = _dim_scales(dim_out, len(kernel_sizes))

        self.stride = stride
        self.paddings = [(k - stride) // 2 for k in kernel_sizes]
        self.convs = nn.ModuleList(
            [
                nn.Conv2d(dim_in, ds, k, stride=stride, padding=(k - stride) // 2)
                for k, ds in zip(kernel_sizes, dim_scales)
            ]
        )

    def forward(self, x):
        weights = [c.weight for c in self.convs]
        biases = [c.bias for c in self.convs]
        return cross_embed(x, weights, biases, self.stride, self.paddings)


# ==========================================
# Hyperparameters & Data Generation
# ==========================================
B = 1
DIM_IN = 74                       # 4*16 + 7 + 3 (upper-air*levels + surface + forcing/static)
DIM_OUT = 128                     # dim[0]
KERNEL_SIZES = (4, 8, 16, 32)     # cross_embed_kernel_sizes[0]
STRIDE = 2                        # cross_embed_strides[0]
H = 800                           # 640 + 2*80 boundary padding
W = 1440                          # 1280 + 2*80 boundary padding


def get_inputs():
    torch.manual_seed(42)
    return [torch.randn(B, DIM_IN, H, W)]


def get_init_inputs():
    # order matches Model.__init__: (dim_in, dim_out, kernel_sizes, stride)
    return [DIM_IN, DIM_OUT, KERNEL_SIZES, STRIDE]


if __name__ == "__main__":
    m = Model(*get_init_inputs()).eval()
    x = get_inputs()
    with torch.inference_mode():
        out = m(*x)
    print(type(out), out.shape)
    assert out.shape[1] == DIM_OUT and out.shape[2:] == (H // STRIDE, W // STRIDE)
    print("ok")
