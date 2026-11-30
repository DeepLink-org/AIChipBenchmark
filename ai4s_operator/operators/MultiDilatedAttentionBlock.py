"""
MultiDilatedAttentionBlock - 3 dilated Conv+BN+ReLU branches (rates 1/2/4) gated
by sigmoid weights derived from global concat(GAP, GMP) context, then summed.
Used in v9fold1 of the TorNet (MIT-LL) tornado-detection model on polarimetric
WSR-88D radar tiles.

From: tornet-Higgins-main/scripts/tornado_detection/fold1.py:multi_dilated_attention_block

Core operation (Keras NHWC -> PyTorch NCHW), real config (start_filters=48,
mid_filters=64, dilation_rates=[1,2,4]):
  1. b1 = ReLU(BN(Conv2D(64, 3, dilation=1, padding=1, bias=False)(x)))
     b2 = ReLU(BN(Conv2D(64, 3, dilation=2, padding=2, bias=False)(x)))
     b4 = ReLU(BN(Conv2D(64, 3, dilation=4, padding=4, bias=False)(x)))
  2. ctx = concat(GAP(x), GMP(x))                            # (B, 2*Cin) = (B, 96)
  3. w_i = sigmoid(Dense(64)(ctx))   for i in {1, 2, 4}      # (B, 64)
  4. out = b1*w_1 + b2*w_2 + b4*w_4                          # (B, 64, H, W)

Notes:
  - Source uses NHWC (Keras). This file uses NCHW (PyTorch).
  - Source uses `kernel_initializer="he_normal"`, `kernel_regularizer=l2(...)`,
    `use_bias=False` on the dilated convs. Regularizer is training-only metadata
    (no runtime cost in forward); dropped. He/Glorot init replaced by PyTorch
    defaults (variance-equivalent for fp32 forward).
  - Dilation rates [1,2,4] are constants in the production config; the 3
    branches are unrolled here (no Python for-loop) per skill §9.1 "explicit
    tensor in / explicit tensor out".
  - Branches are summed sequentially (b1 + b2 + b4) rather than via
    torch.stack(...).sum(0) to keep accumulation order numerically stable under
    low-precision (fp16/bf16) backends.
  - Shapes mirror the real v9fold1 run (profile evidence
    _tmp/profile_out/per_layer.csv):
        x:   (B, 48, 60, 120)  <- WRN/SE block out, start_filters=48
        out: (B, 64, 60, 120)  <- mid_filters=64
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# Core multi_dilated_attention_block operator (explicit tensors)
# ==========================================
def multi_dilated_attention_block(
    x,
    w_conv1, w_conv2, w_conv4,
    bn1_w, bn1_b, bn1_m, bn1_v,
    bn2_w, bn2_b, bn2_m, bn2_v,
    bn4_w, bn4_b, bn4_m, bn4_v,
    gw1, gb1, gw2, gb2, gw4, gb4,
    bn_eps=1e-3,
):
    """Functional core. Every input is a single tensor; no list/tuple-of-tensor
    containers, no self.

    Args:
        x: (B, Cin, H, W) feature map.
        w_conv{1,2,4}: dilated conv weights, (Cout, Cin, 3, 3). No bias.
        bn{1,2,4}_{w,b,m,v}: BN gamma / beta / running_mean / running_var, (Cout,).
        gw{1,2,4}, gb{1,2,4}: gate Linear weight (Cout, 2*Cin) and bias (Cout,).
        bn_eps: BN epsilon. Keras BatchNormalization default is 1e-3.
    Returns:
        (B, Cout, H, W) tensor.
    """
    # Global context: concat(GAP, GMP).
    gap = x.mean(dim=(2, 3))                       # (B, Cin)
    gmp = x.amax(dim=(2, 3))                       # (B, Cin)
    ctx = torch.cat([gap, gmp], dim=1)             # (B, 2*Cin)

    B = x.shape[0]
    Cout = w_conv1.shape[0]

    # ---- branch with dilation=1 ----
    b1 = F.conv2d(x, w_conv1, bias=None, stride=1, padding=1, dilation=1)
    b1 = F.batch_norm(b1, bn1_m, bn1_v, weight=bn1_w, bias=bn1_b,
                      training=False, eps=bn_eps)
    b1 = F.relu(b1)
    g1 = torch.sigmoid(F.linear(ctx, gw1, gb1)).view(B, Cout, 1, 1)
    out = b1 * g1

    # ---- branch with dilation=2 ----
    b2 = F.conv2d(x, w_conv2, bias=None, stride=1, padding=2, dilation=2)
    b2 = F.batch_norm(b2, bn2_m, bn2_v, weight=bn2_w, bias=bn2_b,
                      training=False, eps=bn_eps)
    b2 = F.relu(b2)
    g2 = torch.sigmoid(F.linear(ctx, gw2, gb2)).view(B, Cout, 1, 1)
    out = out + b2 * g2

    # ---- branch with dilation=4 ----
    b4 = F.conv2d(x, w_conv4, bias=None, stride=1, padding=4, dilation=4)
    b4 = F.batch_norm(b4, bn4_m, bn4_v, weight=bn4_w, bias=bn4_b,
                      training=False, eps=bn_eps)
    b4 = F.relu(b4)
    g4 = torch.sigmoid(F.linear(ctx, gw4, gb4)).view(B, Cout, 1, 1)
    out = out + b4 * g4

    return out


# ==========================================
# Model wrapper for end-to-end testing
# ==========================================
class Model(nn.Module):
    def __init__(self, in_channels, filters):
        super().__init__()
        torch.manual_seed(42)  # deterministic weights across process runs

        self.conv1 = nn.Conv2d(in_channels, filters, kernel_size=3,
                               padding=1, dilation=1, bias=False)
        self.conv2 = nn.Conv2d(in_channels, filters, kernel_size=3,
                               padding=2, dilation=2, bias=False)
        self.conv4 = nn.Conv2d(in_channels, filters, kernel_size=3,
                               padding=4, dilation=4, bias=False)

        self.bn1 = nn.BatchNorm2d(filters, eps=1e-3)
        self.bn2 = nn.BatchNorm2d(filters, eps=1e-3)
        self.bn4 = nn.BatchNorm2d(filters, eps=1e-3)

        # Randomize BN running stats so BN is non-trivial during inference
        # (real trained weights have non-default running_mean / running_var).
        for bn in (self.bn1, self.bn2, self.bn4):
            bn.running_mean.normal_(mean=0.0, std=0.1)
            bn.running_var.uniform_(0.5, 1.5)

        self.gate1 = nn.Linear(2 * in_channels, filters)
        self.gate2 = nn.Linear(2 * in_channels, filters)
        self.gate4 = nn.Linear(2 * in_channels, filters)

    def forward(self, x):
        return multi_dilated_attention_block(
            x,
            self.conv1.weight, self.conv2.weight, self.conv4.weight,
            self.bn1.weight, self.bn1.bias, self.bn1.running_mean, self.bn1.running_var,
            self.bn2.weight, self.bn2.bias, self.bn2.running_mean, self.bn2.running_var,
            self.bn4.weight, self.bn4.bias, self.bn4.running_mean, self.bn4.running_var,
            self.gate1.weight, self.gate1.bias,
            self.gate2.weight, self.gate2.bias,
            self.gate4.weight, self.gate4.bias,
        )


# ==========================================
# Hyperparameters & Data Generation
# ==========================================
# Real production sizes from v9fold1 (per_layer.csv):
#   mdab_sepconv_d1 out (None, 60, 120, 64), input from WRN/SE (None, 60, 120, 48)
B = 8                # batch_size used during profiling
IN_CHANNELS = 48     # start_filters in fold1.DEFAULT_CONFIG
FILTERS = 64         # mid_filters in fold1.DEFAULT_CONFIG
H = 60               # 120 (img_shape_x) / stride 2
W = 120              # 240 (img_shape_y) / stride 2


def get_inputs():
    """Inputs to Model.forward(...). Returns a list."""
    torch.manual_seed(42)
    return [torch.randn(B, IN_CHANNELS, H, W)]


def get_init_inputs():
    """Args to Model(...). Order matches __init__."""
    return [IN_CHANNELS, FILTERS]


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
