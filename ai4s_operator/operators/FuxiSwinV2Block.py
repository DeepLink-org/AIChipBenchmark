"""
FuxiSwinV2Block - Swin Transformer V2 block (windowed cosine attention + MLP),
the dominant compute of the CREDIT FuXi (fuxi_6h) weather model.

From: timm/models/swin_transformer_v2.py:SwinTransformerV2Block
      (instantiated inside credit/models/fuxi.py:UTransformer via
       timm SwinTransformerV2Stage)
Model: NSF NCAR CREDIT fuxi_6h (HF djgagne2/fuxi_6h), 6-hour ERA5 forecaster.
Profile: torch.profiler on a real forward (fuxi_6h_single_step.yml). The
         SwinV2Block family is 86.5% of forward GPU time (16 blocks: 8 W-MSA +
         8 SW-MSA, each ~12 ms). Internally GEMM-dominated (qkv/proj/MLP Linear
         ~70% of total GPU; the windowed QK/AV bmm is only ~3%).

Core operation (res-post-norm Swin V2 block on a [B, H, W, C] feature map):
  1. (SW-MSA only) cyclic shift via torch.roll
  2. partition into non-overlapping window_size x window_size windows
  3. cosine window attention:
       q,k,v = Linear(x); attn = normalize(q) @ normalize(k)^T
       attn *= clamp(logit_scale, max=log(100)).exp()           # learnable, per-head
       attn += continuous relative position bias  (16*sigmoid(cpb_mlp(coords)))
       (SW-MSA) attn += shifted-window mask
       x = softmax(attn) @ v ; x = Linear(x)
  4. window reverse + (SW-MSA) reverse shift
  5. x = shortcut + LayerNorm(attn_out)                          # POST-norm
  6. x = x + LayerNorm(MLP(x)),  MLP = Linear(C->4C)->GELU->Linear(4C->C)

Notes:
  - torch-only. Reimplements timm's SwinTransformerV2Block + WindowAttention;
    timm is a forbidden dependency. window_partition/reverse inlined.
  - The continuous relative position bias is produced in the source by a small
    MLP cpb_mlp(log-spaced coord table) gathered through relative_position_index
    then 16*sigmoid(.). It depends ONLY on window geometry (not on data) and is
    <0.1% of runtime, so per the extraction rules (Step 5) it is collapsed into
    a precomputed `rel_pos_bias` buffer of shape [num_heads, N, N]. The cpb_mlp
    and the gather are dropped.
  - The shifted-window attention mask (SW-MSA) is also geometry-only precompute;
    it is built faithfully (torch-only) in Model.__init__ and passed in as a
    buffer. W-MSA uses mask=None.
  - qkv uses a single Linear with bias = cat(q_bias, 0, v_bias) in the source
    (k has no bias). Here qkv_bias is a single [3C] parameter (the k-third being
    zero is a value detail that does not affect kernels).
  - Dropout (attn/proj/drop_path all 0.0 in fuxi config) dropped. use_spectral_norm
    is a weight reparametrization on the outer model, not applied to these
    nn.Linear inside timm; nothing to strip here.
  - reason_for_inclusion: profiler Top-1 op family (86.5%), 16x repeated. Swin V2
    is a generic CV backbone block, so the AI4S characteristic is the workload
    SHAPE (batch 1, large lat/lon atmospheric grid 105x182, dim 1024) -> kept as
    a documented hotspot exception. The cosine-attention + log-spaced continuous
    position bias is a Swin-V2-specific computation (not vanilla attention).

Real production config (one block): dim=1024, num_heads=8, window_size=(7,7),
input_resolution=(105,182) [=(100,180) after DownBlock, zero-padded to /7],
mlp_ratio=4. W-MSA: shift=(0,0). SW-MSA: shift=(3,3). Input [1,105,182,1024].
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# Helpers (inlined from timm)
# ==========================================
def window_partition(x, window_size):
    # x: [B, H, W, C] -> [num_windows*B, wh, ww, C]
    B, H, W, C = x.shape
    wh, ww = window_size
    x = x.view(B, H // wh, wh, W // ww, ww, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, wh, ww, C)


def window_reverse(windows, window_size, img_size):
    # [num_windows*B, wh, ww, C] -> [B, H, W, C]
    H, W = img_size
    wh, ww = window_size
    C = windows.shape[-1]
    x = windows.view(-1, H // wh, W // ww, wh, ww, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, H, W, C)


def build_attn_mask(input_resolution, window_size, shift_size):
    """Shifted-window attention mask (geometry-only). None if no shift."""
    if not (shift_size[0] or shift_size[1]):
        return None
    H, W = input_resolution
    wh, ww = window_size
    img_mask = torch.zeros((1, H, W, 1))
    cnt = 0
    for h in ((0, -wh), (-wh, -shift_size[0]), (-shift_size[0], None)):
        for w in ((0, -ww), (-ww, -shift_size[1]), (-shift_size[1], None)):
            img_mask[:, h[0]:h[1], w[0]:w[1], :] = cnt
            cnt += 1
    mw = window_partition(img_mask, window_size).view(-1, wh * ww)
    attn_mask = mw.unsqueeze(1) - mw.unsqueeze(2)
    return attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)


# ==========================================
# Core Swin V2 block (explicit tensors)
# ==========================================
def swin_v2_block(
    x,
    qkv_weight, qkv_bias, proj_weight, proj_bias, logit_scale, rel_pos_bias,
    norm1_weight, norm1_bias, norm2_weight, norm2_bias,
    fc1_weight, fc1_bias, fc2_weight, fc2_bias,
    attn_mask, num_heads, window_size, shift_size,
):
    """
    x: [B, H, W, C] (channel-last). rel_pos_bias: [num_heads, N, N].
    attn_mask: [num_windows, N, N] or None (W-MSA). Returns [B, H, W, C].
    """
    B, H, W, C = x.shape
    wh, ww = window_size
    N = wh * ww
    shortcut = x

    has_shift = shift_size[0] != 0 or shift_size[1] != 0
    sx = torch.roll(x, (-shift_size[0], -shift_size[1]), dims=(1, 2)) if has_shift else x

    # pad to a multiple of the window (no-op for the fuxi 105x182 / win7 case)
    pad_h = (wh - H % wh) % wh
    pad_w = (ww - W % ww) % ww
    sx = F.pad(sx, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = sx.shape[1], sx.shape[2]

    xw = window_partition(sx, window_size).view(-1, N, C)  # [nW*B, N, C]
    Bn = xw.shape[0]

    # cosine window attention
    qkv = F.linear(xw, qkv_weight, qkv_bias).reshape(Bn, N, 3, num_heads, C // num_heads)
    qkv = qkv.permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)                                  # [Bn, nH, N, hd]
    attn = F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1)
    attn = attn * torch.clamp(logit_scale, max=math.log(1.0 / 0.01)).exp()
    attn = attn + rel_pos_bias.unsqueeze(0)
    if attn_mask is not None:
        nW = attn_mask.shape[0]
        attn = attn.view(-1, nW, num_heads, N, N) + attn_mask.unsqueeze(1).unsqueeze(0)
        attn = attn.view(-1, num_heads, N, N)
    attn = attn.softmax(dim=-1)
    out = (attn @ v).transpose(1, 2).reshape(Bn, N, C)
    out = F.linear(out, proj_weight, proj_bias)

    # merge windows + reverse shift
    out = out.view(-1, wh, ww, C)
    sx = window_reverse(out, window_size, (Hp, Wp))[:, :H, :W, :].contiguous()
    attn_out = torch.roll(sx, shift_size, dims=(1, 2)) if has_shift else sx

    # res-post-norm 1 (attention)
    x = shortcut + F.layer_norm(attn_out, (C,), norm1_weight, norm1_bias)

    # res-post-norm 2 (MLP)
    xf = x.reshape(B, -1, C)
    m = F.linear(xf, fc1_weight, fc1_bias)
    m = F.gelu(m)
    m = F.linear(m, fc2_weight, fc2_bias)
    xf = xf + F.layer_norm(m, (C,), norm2_weight, norm2_bias)
    return xf.reshape(B, H, W, C)


# ==========================================
# Model wrapper for end-to-end testing
# ==========================================
class Model(nn.Module):
    def __init__(
        self,
        dim: int = 1024,
        num_heads: int = 8,
        window_size: tuple = (7, 7),
        shift_size: tuple = (3, 3),
        input_resolution: tuple = (105, 182),
        mlp_ratio: int = 4,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.window_size = tuple(window_size)
        self.shift_size = tuple(shift_size)
        N = window_size[0] * window_size[1]
        hidden = int(dim * mlp_ratio)

        self.qkv_weight = nn.Parameter(torch.randn(3 * dim, dim) * 0.02)
        self.qkv_bias = nn.Parameter(torch.zeros(3 * dim))
        self.proj_weight = nn.Parameter(torch.randn(dim, dim) * 0.02)
        self.proj_bias = nn.Parameter(torch.zeros(dim))
        self.logit_scale = nn.Parameter(torch.full((num_heads, 1, 1), math.log(10.0)))

        self.norm1_weight = nn.Parameter(torch.ones(dim))
        self.norm1_bias = nn.Parameter(torch.zeros(dim))
        self.norm2_weight = nn.Parameter(torch.ones(dim))
        self.norm2_bias = nn.Parameter(torch.zeros(dim))

        self.fc1_weight = nn.Parameter(torch.randn(hidden, dim) * 0.02)
        self.fc1_bias = nn.Parameter(torch.zeros(hidden))
        self.fc2_weight = nn.Parameter(torch.randn(dim, hidden) * 0.02)
        self.fc2_bias = nn.Parameter(torch.zeros(dim))

        # precomputed continuous relative position bias (see Notes)
        self.register_buffer("rel_pos_bias", torch.randn(num_heads, N, N))
        # geometry-only shifted-window mask (None for W-MSA)
        mask = build_attn_mask(tuple(input_resolution), self.window_size, self.shift_size)
        self.register_buffer("attn_mask", mask, persistent=False)

    def forward(self, x):
        return swin_v2_block(
            x,
            self.qkv_weight, self.qkv_bias, self.proj_weight, self.proj_bias,
            self.logit_scale, self.rel_pos_bias,
            self.norm1_weight, self.norm1_bias, self.norm2_weight, self.norm2_bias,
            self.fc1_weight, self.fc1_bias, self.fc2_weight, self.fc2_bias,
            self.attn_mask, self.num_heads, self.window_size, self.shift_size,
        )


# ==========================================
# Hyperparameters & Data Generation
# ==========================================
B = 1
DIM = 1024              # fuxi dim
NUM_HEADS = 8           # config num_heads
WINDOW_SIZE = (7, 7)    # config window_size
SHIFT_SIZE = (3, 3)     # SW-MSA (window_size//2); use (0, 0) for W-MSA
INPUT_RES = (105, 182)  # (100,180) after DownBlock, zero-padded up to /7
MLP_RATIO = 4
H, W = INPUT_RES


def get_inputs():
    torch.manual_seed(42)
    return [torch.randn(B, H, W, DIM)]


def get_init_inputs():
    # order matches Model.__init__
    return [DIM, NUM_HEADS, WINDOW_SIZE, SHIFT_SIZE, INPUT_RES, MLP_RATIO]


if __name__ == "__main__":
    m = Model(*get_init_inputs()).eval()
    x = get_inputs()
    with torch.inference_mode():
        out = m(*x)
    print(type(out), out.shape)
    assert out.shape == x[0].shape
    print("ok")
