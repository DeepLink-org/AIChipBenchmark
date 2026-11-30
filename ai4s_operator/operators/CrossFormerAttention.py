"""
CrossFormerAttention - WXFormer long/short windowed self-attention.

From: credit/models/crossformer.py:Attention
Model: NSF NCAR CREDIT WXFormer (CrossFormer), 6-hour ERA5 forecaster.
Profile: torch.profiler on a real predict step (model_predict.yml). The whole
         Attention family is the #1 hotspot (~47% of forward GPU time); the
         stage-2 "long" variant below is the single largest attention
         contributor (~16.7%).

Core operation (one window-attention call on a [B, C, H, W] feature map):
  1. channel-wise LayerNorm (normalize over the C axis)
  2. partition H,W into non-overlapping windows
       - short: local windows   "(h s1)(w s2)" -> windows of (wsz, wsz)
       - long : strided windows  "(l1 h)(l2 w)" -> global dilated sampling
  3. 1x1 conv to QKV, split into heads -> [Bw, heads, wsz*wsz, dim_head]
  4. scaled dot-product:  sim = (q*scale) @ k^T
  5. add a (shared-across-heads) relative position bias
  6. softmax -> attn @ v
  7. merge heads, 1x1 conv projection
  8. un-partition windows back to [B, C, H, W]

Notes:
  - torch-only. All einops `rearrange` calls are rewritten as reshape/permute.
  - The relative position bias in the source is produced every forward by a
    small MLP (DynamicPositionBias, Linear->LayerNorm->ReLU x3 -> Linear) whose
    output is gathered through a fixed `rel_pos_indices` table. That bias is a
    function of window positions ONLY (independent of the data) and is <0.1% of
    runtime, so per the extraction rules (Step 5: replace pure precompute with a
    shape/dtype-matched buffer) it is collapsed into a single precomputed
    `rel_pos_bias` buffer of shape [wsz*wsz, wsz*wsz]. The DynamicPositionBias
    MLP and the index gather are intentionally dropped; re-add them only if the
    bias-generation path itself is the optimization target.
  - Dropout (attn/ff_dropout = 0.0 in the production config) is dropped.
  - use_spectral_norm is False at runtime (parser default), so the spectral_norm
    reparametrization on the 1x1 convs is dropped.
  - reason_for_inclusion: profiler Top-1 op family; AI4S characteristic is the
    workload SHAPE (batch=1, large lat/lon grid, multi-level state) rather than
    the attention math itself -> collected as a documented hotspot exception.

Real production configs (dim, attn_type, window_size, dim_head), input is the
stage feature map [1, dim, H, W] after the encoder downsampling:
  stage0: (128,  short, 10, 32) / (128,  long, 10, 32)   H,W = 400, 720
  stage1: (256,  short, 10, 32) / (256,  long,  5, 32)   H,W = 200, 360
  stage2: (512,  short, 10, 32) / (512,  long,  2, 32)   H,W = 100, 180  <- default (long)
  stage3: (1024, short, 10, 32) / (1024, long,  1, 32)   H,W =  50,  90
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# Core long/short window attention (explicit tensors)
# ==========================================
def window_attention(
    x,
    norm_g,
    norm_b,
    qkv_weight,
    out_weight,
    out_bias,
    rel_pos_bias,
    attn_type,
    window_size,
    heads,
    scale,
    eps=1e-5,
):
    """
    Args:
        x:            [B, dim, H, W] feature map
        norm_g, norm_b: channel LayerNorm affine params, each [1, dim, 1, 1]
        qkv_weight:   1x1 conv weight [inner*3, dim, 1, 1]  (no bias)
        out_weight:   1x1 conv weight [dim, inner, 1, 1]
        out_bias:     1x1 conv bias   [dim]
        rel_pos_bias: [wsz*wsz, wsz*wsz] additive bias (shared across heads)
        attn_type:    "short" or "long"
        window_size:  wsz (window edge length)
        heads:        number of attention heads
        scale:        query scaling (dim_head ** -0.5)
    Returns:
        [B, dim, H, W]
    """
    b, dim, H, W = x.shape
    wsz = window_size
    hh, ww = H // wsz, W // wsz

    # 1) channel-wise LayerNorm (over C)
    mean = x.mean(dim=1, keepdim=True)
    var = x.var(dim=1, unbiased=False, keepdim=True)
    x = (x - mean) / (var + eps).sqrt() * norm_g + norm_b

    # 2) window partition  -> [Bw, dim, wsz, wsz]
    if attn_type == "short":
        # "b d (h s1) (w s2) -> (b h w) d s1 s2"
        x = (
            x.reshape(b, dim, hh, wsz, ww, wsz)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(b * hh * ww, dim, wsz, wsz)
        )
    else:  # long
        # "b d (l1 h) (l2 w) -> (b h w) d l1 l2"   (l1 = l2 = wsz, outer)
        x = (
            x.reshape(b, dim, wsz, hh, wsz, ww)
            .permute(0, 3, 5, 1, 2, 4)
            .reshape(b * hh * ww, dim, wsz, wsz)
        )

    Bw = b * hh * ww

    # 3) qkv 1x1 conv + split heads -> [Bw, heads, wsz*wsz, dim_head]
    qkv = F.conv2d(x, qkv_weight)
    q, k, v = qkv.chunk(3, dim=1)
    dim_head = q.shape[1] // heads

    def split_heads(t):
        # "b (h d) x y -> b h (x y) d"
        return (
            t.reshape(Bw, heads, dim_head, wsz, wsz)
            .permute(0, 1, 3, 4, 2)
            .reshape(Bw, heads, wsz * wsz, dim_head)
        )

    q, k, v = split_heads(q), split_heads(k), split_heads(v)
    q = q * scale

    # 4-6) attention with relative position bias
    sim = torch.einsum("b h i d, b h j d -> b h i j", q, k)
    sim = sim + rel_pos_bias
    attn = sim.softmax(dim=-1)
    out = torch.einsum("b h i j, b h j d -> b h i d", attn, v)

    # 7) merge heads + output 1x1 conv
    # "b h (x y) d -> b (h d) x y"
    out = (
        out.reshape(Bw, heads, wsz, wsz, dim_head)
        .permute(0, 1, 4, 2, 3)
        .reshape(Bw, heads * dim_head, wsz, wsz)
    )
    out = F.conv2d(out, out_weight, out_bias)  # -> [Bw, dim, wsz, wsz]

    # 8) un-partition windows
    if attn_type == "short":
        # "(b h w) d s1 s2 -> b d (h s1) (w s2)"
        out = (
            out.reshape(b, hh, ww, dim, wsz, wsz)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(b, dim, hh * wsz, ww * wsz)
        )
    else:  # long
        # "(b h w) d l1 l2 -> b d (l1 h) (l2 w)"
        out = (
            out.reshape(b, hh, ww, dim, wsz, wsz)
            .permute(0, 3, 4, 1, 5, 2)
            .reshape(b, dim, wsz * hh, wsz * ww)
        )
    return out


# ==========================================
# Model wrapper for end-to-end testing
# ==========================================
class Model(nn.Module):
    def __init__(
        self,
        dim: int = 512,
        attn_type: str = "long",
        window_size: int = 2,
        dim_head: int = 32,
    ):
        super().__init__()
        assert attn_type in {"short", "long"}
        self.dim = dim
        self.attn_type = attn_type
        self.window_size = window_size
        self.dim_head = dim_head
        self.heads = dim // dim_head
        self.scale = dim_head**-0.5
        inner_dim = dim_head * self.heads

        self.norm_g = nn.Parameter(torch.ones(1, dim, 1, 1))
        self.norm_b = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.qkv_weight = nn.Parameter(torch.randn(inner_dim * 3, dim, 1, 1) * 0.02)
        self.out_weight = nn.Parameter(torch.randn(dim, inner_dim, 1, 1) * 0.02)
        self.out_bias = nn.Parameter(torch.zeros(dim))

        wsz = window_size
        # precomputed positional bias (see Notes): shared across heads
        self.register_buffer("rel_pos_bias", torch.randn(wsz * wsz, wsz * wsz))

    def forward(self, x):
        return window_attention(
            x,
            self.norm_g,
            self.norm_b,
            self.qkv_weight,
            self.out_weight,
            self.out_bias,
            self.rel_pos_bias,
            attn_type=self.attn_type,
            window_size=self.window_size,
            heads=self.heads,
            scale=self.scale,
        )


# ==========================================
# Hyperparameters & Data Generation
# ==========================================
B = 1
DIM = 512            # stage2 hidden dim (config: dim=[128,256,512,1024])
ATTN_TYPE = "long"   # stage2 long attention = single largest attention hotspot
WINDOW_SIZE = 2      # global_window_size[2] (long); short uses local_window_size=10
DIM_HEAD = 32        # config default
H = 100              # stage2 latitude  (800 padded / 2^3)
W = 180              # stage2 longitude (1440 padded / 2^3)


def get_inputs():
    torch.manual_seed(42)
    return [torch.randn(B, DIM, H, W)]


def get_init_inputs():
    # order matches Model.__init__: (dim, attn_type, window_size, dim_head)
    return [DIM, ATTN_TYPE, WINDOW_SIZE, DIM_HEAD]


if __name__ == "__main__":
    m = Model(*get_init_inputs()).eval()
    x = get_inputs()
    with torch.inference_mode():
        out = m(*x)
    print(type(out), out.shape)
    assert out.shape == x[0].shape, (out.shape, x[0].shape)
    print("ok")
