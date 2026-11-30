"""
MultiDilatedAttentionHead - produces a single-channel spatial attention map by
fusing three dilated 1x1 sigmoid Conv2D branches (rates 1/2/4), each scalar-
gated by a Dense layer driven by the global concat(GAP, GMP) context. Used in
v9fold1 of the TorNet (MIT-LL) tornado-detection model.

From: tornet-Higgins-main/scripts/tornado_detection/fold1.py:multi_dilated_attention_head

Core operation (Keras NHWC -> PyTorch NCHW), real config (in_channels=64 from
MDAB output, dilation_rates=[1,2,4]):
  1. a1 = sigmoid(Conv2D(1, 1, dilation=1)(x))               # (B,1,H,W)
     a2 = sigmoid(Conv2D(1, 1, dilation=2)(x))
     a4 = sigmoid(Conv2D(1, 1, dilation=4)(x))
  2. ctx = concat(GAP(x), GMP(x))                            # (B, 2*Cin) = (B, 128)
  3. g_i = sigmoid(Dense(1)(ctx))   for i in {1, 2, 4}       # (B, 1)
  4. fused = a1*g_1 + a2*g_2 + a4*g_4                        # (B, 1, H, W)

Notes:
  - Source uses NHWC (Keras). This file uses NCHW (PyTorch).
  - 1x1 convs with dilation > 1 are semantically identical to dilation=1 (the
    kernel grid collapses to a point); the dilation arg is kept for op-chain
    fidelity with the original Keras graph.
  - Dilation rates [1,2,4] are constants in the production config; the 3
    branches are unrolled here (no Python for-loop) per skill §9.1 "explicit
    tensor in / explicit tensor out".
  - Branches are summed sequentially (a1 + a2 + a4) rather than via
    torch.stack(...).sum(0) to keep accumulation order numerically stable under
    low-precision (fp16/bf16) backends.
  - Downstream usage in fold1.build_model: Multiply()([x, attn]) — this is the
    feature-map gating step; the head itself terminates with the (B,1,H,W) map.
  - Shapes mirror the real v9fold1 run (profile evidence
    _tmp/profile_out/per_layer.csv):
        x:    (B, 64, 60, 120)  <- MDAB output, mid_filters=64
        attn: (B,  1, 60, 120)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# Core multi_dilated_attention_head operator (explicit tensors)
# ==========================================
def multi_dilated_attention_head(
    x,
    w_conv1, b_conv1,
    w_conv2, b_conv2,
    w_conv4, b_conv4,
    gw1, gb1, gw2, gb2, gw4, gb4,
):
    """Functional core. Every input is a single tensor; no list/tuple-of-tensor
    containers, no self.

    Args:
        x: (B, Cin, H, W) feature map.
        w_conv{1,2,4}: 1x1 conv weights (1, Cin, 1, 1).
        b_conv{1,2,4}: 1x1 conv biases (1,).
        gw{1,2,4}, gb{1,2,4}: gate Linear weight (1, 2*Cin) and bias (1,).
    Returns:
        (B, 1, H, W) attention map.
    """
    # Global context: concat(GAP, GMP).
    gap = x.mean(dim=(2, 3))                       # (B, Cin)
    gmp = x.amax(dim=(2, 3))                       # (B, Cin)
    ctx = torch.cat([gap, gmp], dim=1)             # (B, 2*Cin)

    B = x.shape[0]

    # ---- branch with dilation=1 (k=1 -> dilation is a no-op, kept for fidelity)
    a1 = torch.sigmoid(F.conv2d(x, w_conv1, bias=b_conv1, stride=1, padding=0, dilation=1))
    g1 = torch.sigmoid(F.linear(ctx, gw1, gb1)).view(B, 1, 1, 1)
    out = a1 * g1

    # ---- branch with dilation=2 ----
    a2 = torch.sigmoid(F.conv2d(x, w_conv2, bias=b_conv2, stride=1, padding=0, dilation=2))
    g2 = torch.sigmoid(F.linear(ctx, gw2, gb2)).view(B, 1, 1, 1)
    out = out + a2 * g2

    # ---- branch with dilation=4 ----
    a4 = torch.sigmoid(F.conv2d(x, w_conv4, bias=b_conv4, stride=1, padding=0, dilation=4))
    g4 = torch.sigmoid(F.linear(ctx, gw4, gb4)).view(B, 1, 1, 1)
    out = out + a4 * g4

    return out


# ==========================================
# Model wrapper for end-to-end testing
# ==========================================
class Model(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        torch.manual_seed(42)  # deterministic weights across process runs

        # Conv2D(1, k=1, activation='sigmoid') in Keras: use_bias=True by default.
        self.conv1 = nn.Conv2d(in_channels, 1, kernel_size=1, dilation=1)
        self.conv2 = nn.Conv2d(in_channels, 1, kernel_size=1, dilation=2)
        self.conv4 = nn.Conv2d(in_channels, 1, kernel_size=1, dilation=4)

        # Dense(1, activation='sigmoid') in Keras: use_bias=True by default.
        self.gate1 = nn.Linear(2 * in_channels, 1)
        self.gate2 = nn.Linear(2 * in_channels, 1)
        self.gate4 = nn.Linear(2 * in_channels, 1)

    def forward(self, x):
        return multi_dilated_attention_head(
            x,
            self.conv1.weight, self.conv1.bias,
            self.conv2.weight, self.conv2.bias,
            self.conv4.weight, self.conv4.bias,
            self.gate1.weight, self.gate1.bias,
            self.gate2.weight, self.gate2.bias,
            self.gate4.weight, self.gate4.bias,
        )


# ==========================================
# Hyperparameters & Data Generation
# ==========================================
# Real production sizes from v9fold1 (per_layer.csv):
#   attn_d1 out (None, 60, 120, 1), input from MDAB (None, 60, 120, 64)
B = 8                # batch_size used during profiling
IN_CHANNELS = 64     # mid_filters in fold1.DEFAULT_CONFIG (MDAB output channels)
H = 60               # 120 / stride 2
W = 120              # 240 / stride 2


def get_inputs():
    """Inputs to Model.forward(...). Returns a list."""
    torch.manual_seed(42)
    return [torch.randn(B, IN_CHANNELS, H, W)]


def get_init_inputs():
    """Args to Model(...). Order matches __init__."""
    return [IN_CHANNELS]


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = Model(*get_init_inputs()).eval().to(device)
    inputs = [t.to(device) for t in get_inputs()]
    with torch.inference_mode():
        out = m(*inputs)
    print(f"device: {device}")
    print(f"params: {sum(p.numel() for p in m.parameters()):,}")
    print(f"input:  {inputs[0].shape}")
    print(f"output: {out.shape}")
