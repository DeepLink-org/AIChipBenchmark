"""
ShiftedWindowAttentionSwiGLU - Swift ERA5 SwinV2 shifted-window attention block.

From: swift-era5-1.4/src/swift/src/swift/models/swinv2.py:
  window_partition/window_reverse, ModulatedNorm, Attention, FeedForward,
  and one shifted iteration of SwinTransformer.forward.

Core operation:
  1. Reshape a 64x128 ERA5 token grid, apply 8x8 cyclic shift, and partition into
     32 local 16x16 weather-grid windows.
  2. Run cosine-style window attention: qkv projection, q/k normalization,
     learned per-head logit scale, scaled_dot_product_attention, output projection,
     and timestep-modulated LayerNorm.
  3. Reverse windows and shift, apply residual, then run SwiGLU FFN plus a second
     timestep-modulated LayerNorm and residual.

Notes:
  - This mirrors the actually executed shifted branch (odd SwinV2 layers) for
    stockeh/swift-era5-1.4, config era5-swinv2-1.4-scm.
  - The full model uses 12 alternating blocks; this file extracts one high-value
    repeated fusion candidate at the real production token size.
  - Source einops Rearrange/rearrange calls are replaced with reshape/permute.
  - Checkpoint values are not required for benchmarking the operator chain; the
    wrapper initializes shape-compatible tensors.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def window_partition(x: torch.Tensor, window_size: tuple[int, int]) -> torch.Tensor:
    """(B, H, W, C) -> (num_windows*B, window_h, window_w, C)."""
    b, h, w, c = x.shape
    wh, ww = window_size
    x = x.view(b, h // wh, wh, w // ww, ww, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, wh, ww, c)


def window_reverse(
    windows: torch.Tensor, window_size: tuple[int, int], grid_size: tuple[int, int]
) -> torch.Tensor:
    """(num_windows*B, window_h, window_w, C) -> (B, H, W, C)."""
    h, w = grid_size
    wh, ww = window_size
    c = windows.shape[-1]
    x = windows.view(-1, h // wh, w // ww, wh, ww, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, h, w, c)


def modulated_norm(
    x: torch.Tensor,
    t: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    modulation_weight: torch.Tensor,
    modulation_bias: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """LayerNorm followed by timestep-dependent scale and shift."""
    x = F.layer_norm(x, (x.shape[-1],), norm_weight, norm_bias, eps)
    scale, shift = F.linear(t, modulation_weight, modulation_bias).chunk(2, dim=-1)
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def shifted_window_attention_swiglu(
    x: torch.Tensor,
    t: torch.Tensor,
    attn_norm_weight: torch.Tensor,
    attn_norm_bias: torch.Tensor,
    attn_mod_weight: torch.Tensor,
    attn_mod_bias: torch.Tensor,
    qkv_weight: torch.Tensor,
    wo_weight: torch.Tensor,
    logit_scale: torch.Tensor,
    ff_w1_weight: torch.Tensor,
    ff_w2_weight: torch.Tensor,
    ff_norm_weight: torch.Tensor,
    ff_norm_bias: torch.Tensor,
    ff_mod_weight: torch.Tensor,
    ff_mod_bias: torch.Tensor,
    grid_size: tuple[int, int],
    window_size: tuple[int, int],
    shift_size: tuple[int, int],
    heads: int,
) -> torch.Tensor:
    """Functional core for one shifted Swift SwinV2 attention + SwiGLU block."""
    b, n, dim = x.shape
    h, w = grid_size
    wh, ww = window_size
    sh, sw = shift_size
    head_dim = dim // heads
    assert n == h * w

    residual = x
    x_grid = x.view(b, h, w, dim)
    x_grid = torch.roll(x_grid, shifts=(-sh, -sw), dims=(1, 2))

    x_win = window_partition(x_grid, window_size).view(-1, wh * ww, dim)
    repeat_factor = (h // wh) * (w // ww)
    t_windows = t.repeat_interleave(repeat_factor, dim=0)

    qkv = F.linear(x_win, qkv_weight)
    qkv = qkv.view(qkv.shape[0], qkv.shape[1], heads, 3 * head_dim)
    qkv = qkv.permute(0, 2, 1, 3).contiguous()
    q, k, v = qkv.chunk(3, dim=-1)

    scale = torch.clamp(logit_scale, max=math.log(1.0 / 0.01)).exp()
    q = F.normalize(q, dim=-1) * scale
    k = F.normalize(k, dim=-1)
    attn = F.scaled_dot_product_attention(q, k, v, scale=1.0)

    attn = attn.permute(0, 2, 1, 3).contiguous().view(x_win.shape[0], wh * ww, dim)
    attn = F.linear(attn, wo_weight)
    attn = modulated_norm(
        attn,
        t_windows,
        attn_norm_weight,
        attn_norm_bias,
        attn_mod_weight,
        attn_mod_bias,
    )

    attn = attn.view(-1, wh, ww, dim)
    x_grid = window_reverse(attn, window_size, grid_size)
    x_grid = torch.roll(x_grid, shifts=(sh, sw), dims=(1, 2))
    x = residual + x_grid.view(b, n, dim)

    ff_gate, ff_up = F.linear(x, ff_w1_weight).chunk(2, dim=-1)
    ff = F.linear(F.silu(ff_gate) * ff_up, ff_w2_weight)
    ff = modulated_norm(
        ff,
        t,
        ff_norm_weight,
        ff_norm_bias,
        ff_mod_weight,
        ff_mod_bias,
    )
    return x + ff


class Model(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        grid_size: tuple[int, int],
        window_size: tuple[int, int],
        shift_size: tuple[int, int],
    ):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.grid_size = grid_size
        self.window_size = window_size
        self.shift_size = shift_size
        hidden_dim = int(8 / 3.0 * dim)

        self.attn_norm_weight = nn.Parameter(torch.ones(dim))
        self.attn_norm_bias = nn.Parameter(torch.zeros(dim))
        self.attn_mod_weight = nn.Parameter(torch.empty(dim * 2, dim))
        self.attn_mod_bias = nn.Parameter(torch.zeros(dim * 2))
        self.qkv_weight = nn.Parameter(torch.empty(dim * 3, dim))
        self.wo_weight = nn.Parameter(torch.empty(dim, dim))
        self.logit_scale = nn.Parameter(torch.log(10 * torch.ones(1, heads, 1, 1)))

        self.ff_w1_weight = nn.Parameter(torch.empty(hidden_dim * 2, dim))
        self.ff_w2_weight = nn.Parameter(torch.empty(dim, hidden_dim))
        self.ff_norm_weight = nn.Parameter(torch.ones(dim))
        self.ff_norm_bias = nn.Parameter(torch.zeros(dim))
        self.ff_mod_weight = nn.Parameter(torch.empty(dim * 2, dim))
        self.ff_mod_bias = nn.Parameter(torch.zeros(dim * 2))
        self.reset_parameters()

    def reset_parameters(self):
        for p in [
            self.qkv_weight,
            self.wo_weight,
            self.ff_w1_weight,
            self.ff_w2_weight,
        ]:
            nn.init.trunc_normal_(p, std=0.02)
        nn.init.zeros_(self.attn_mod_weight)
        nn.init.zeros_(self.ff_mod_weight)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return shifted_window_attention_swiglu(
            x,
            t,
            self.attn_norm_weight,
            self.attn_norm_bias,
            self.attn_mod_weight,
            self.attn_mod_bias,
            self.qkv_weight,
            self.wo_weight,
            self.logit_scale,
            self.ff_w1_weight,
            self.ff_w2_weight,
            self.ff_norm_weight,
            self.ff_norm_bias,
            self.ff_mod_weight,
            self.ff_mod_bias,
            self.grid_size,
            self.window_size,
            self.shift_size,
            self.heads,
        )


# Hyperparameters & Data Generation
B = 1
GRID_SIZE = (64, 128)      # 128x256 ERA5 field with patch_size=(2, 2)
WINDOW_SIZE = (16, 16)    # Swift config window_size
SHIFT_SIZE = (8, 8)       # Swift config shift_size, active on odd layers
DIM = 1056
HEADS = 12


def get_inputs():
    """Inputs for Model.forward(...). Return a list."""
    torch.manual_seed(42)
    n_tokens = GRID_SIZE[0] * GRID_SIZE[1]
    x = torch.randn(B, n_tokens, DIM)
    t = torch.randn(B, DIM)
    return [x, t]


def get_init_inputs():
    """Positional args for Model(...). Return a list."""
    return [DIM, HEADS, GRID_SIZE, WINDOW_SIZE, SHIFT_SIZE]
