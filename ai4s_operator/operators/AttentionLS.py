"""
AttentionLS (Long-Short Term Attention) Operator

From: surya/models/transformer_ls.py:AttentionLS

Core long-short term attention combining:
  - Dynamic Projection (Long-range): compress K,V into r tokens via learned projection
  - Window Attention (Short-range): each query attends within a local (4w^2) window
  - Global Token attention: optional CLS token attends to all patches
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# Helper functions (extracted from AttentionLS)
# ==========================================

def get_overlapping_tiles(x: torch.Tensor, img_size: int, window_size: int) -> torch.Tensor:
    """Get overlapping 2D tiles so each query sees neighbours within a window."""
    b, h, _, d = x.shape
    side_size = max(window_size // 2, 1)
    total_size = 2 * side_size + window_size
    kv_group_size = window_size
    kv_width = img_size

    x = x.view(b, h, kv_width, kv_width, d)
    x = F.pad(x, [0, 0, side_size, side_size, side_size, side_size], value=0)

    out_shape = [
        b, h,
        kv_width // kv_group_size,
        kv_width // kv_group_size,
        total_size, total_size, d,
    ]
    in_stride = x.stride()
    out_stride = [
        in_stride[0], in_stride[1],
        in_stride[2] * kv_group_size,
        in_stride[3] * kv_group_size,
        in_stride[2], in_stride[3], in_stride[4],
    ]
    return x.as_strided(size=out_shape, stride=out_stride)


def compute_window_scores(
    q: torch.Tensor, k: torch.Tensor,
    img_size: int, window_size: int,
    rpe_table: torch.Tensor | None = None,
    rpe_index: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute inner products for window attention."""
    b, h, _, d = q.shape
    side_size = max(window_size // 2, 1)
    kv_width = 2 * side_size + window_size
    q_n_group = img_size // window_size

    q_tiles = q.reshape(
        b, h, q_n_group, window_size, q_n_group, window_size, d
    ).permute(0, 1, 2, 4, 3, 5, 6)
    q_tiles = q_tiles.contiguous().view(b, h, q_n_group, q_n_group, -1, d)

    k_tiles = get_overlapping_tiles(k, img_size, window_size)
    k_tiles = k_tiles.contiguous().view(b, h, q_n_group, q_n_group, -1, d)
    dot_tiles = q_tiles.matmul(k_tiles.transpose(-1, -2))

    dot_tiles = dot_tiles.view(b, h, q_n_group, q_n_group, -1, kv_width, kv_width)
    dot_tiles[:, :, 0, :, :, :side_size].fill_(float("-inf"))
    dot_tiles[:, :, -1, :, :, -side_size:].fill_(float("-inf"))
    dot_tiles[:, :, :, 0, :, :, :side_size].fill_(float("-inf"))
    dot_tiles[:, :, :, -1, :, :, -side_size:].fill_(float("-inf"))

    dot_tiles = dot_tiles.view(b, h, q_n_group, q_n_group, -1, kv_width ** 2)

    if rpe_table is not None and rpe_index is not None:
        w2 = int(window_size * window_size)
        w_pad = int(0.5 * window_size)
        local_relative_position_bias = rpe_table[rpe_index.view(-1)].view(
            1, w2, (w_pad * 2 + window_size) ** 2, -1
        )
        local_relative_position_bias = (
            local_relative_position_bias.permute(0, 3, 1, 2)
            .expand(b, -1, -1, -1)
            .unsqueeze(2)
            .unsqueeze(2)
        )
        dot_tiles = dot_tiles + local_relative_position_bias

    return dot_tiles


def compute_window_pv(
    attn: torch.Tensor, v: torch.Tensor,
    img_size: int, window_size: int,
) -> torch.Tensor:
    """Compute attention-weighted values for window attention."""
    b, h, n_group, _, w2, n_k = attn.shape
    d = v.shape[-1]
    v_tiles = get_overlapping_tiles(v, img_size, window_size)
    v_tiles = v_tiles.contiguous().view(b, h, n_group, n_group, -1, d)
    pv = attn.matmul(v_tiles)
    ret = ungroup_dots(pv, window_size)
    return ret


def group_dots(dots: torch.Tensor, img_size: int, window_size: int) -> torch.Tensor:
    """Reshape tokens from flat to grouped 2D layout."""
    b, h = dots.shape[:2]
    n_group = img_size // window_size
    dots = dots.reshape(
        b, h, n_group, window_size, n_group, window_size, -1
    ).permute(0, 1, 2, 4, 3, 5, 6)
    dots = dots.contiguous().view(
        b, h, n_group, n_group, window_size * window_size, -1
    )
    return dots


def ungroup_dots(dots: torch.Tensor, window_size: int) -> torch.Tensor:
    """Inverse of group_dots."""
    b, h, n_group, _, _, n_keys = dots.shape
    dots = dots.reshape(
        b, h, n_group, n_group, window_size, window_size, -1
    ).permute(0, 1, 2, 4, 3, 5, 6)
    dots = dots.contiguous().view(b, h, -1, n_keys)
    return dots


# ==========================================
# Core AttentionLS operator (explicit tensors)
# ==========================================

def attention_ls(
    x: torch.Tensor,
    qkv_weight: torch.Tensor,
    qkv_bias: torch.Tensor | None,
    proj_weight: torch.Tensor,
    proj_bias: torch.Tensor | None,
    dp_weight: torch.Tensor | None,
    dp_bias: torch.Tensor | None,
    dp_ln_weight: torch.Tensor,
    dp_ln_bias: torch.Tensor,
    full_ln_weight: torch.Tensor,
    full_ln_bias: torch.Tensor,
    num_heads: int,
    scale: float,
    window_size: int,
    dp_rank: int,
    nglo: int,
    img_size: int,
    rpe_table: torch.Tensor | None = None,
    rpe_index: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Long-Short Term Attention forward pass with explicit tensor arguments.

    Args:
        x: [B, N, C] input features, N = img_size*img_size + nglo
        qkv_weight: [3*C, C] QKV projection weight
        qkv_bias: [3*C] or None
        proj_weight: [C, C] output projection weight
        proj_bias: [C] or None
        dp_weight: [dp_rank*num_heads, C] dynamic projection weight (None if dp_rank==0)
        dp_bias: [dp_rank*num_heads] or None
        dp_ln_weight: [C] DualLN weight for dynamic projection
        dp_ln_bias: [C] DualLN bias for dynamic projection
        full_ln_weight: [C] DualLN weight for full tokens
        full_ln_bias: [C] DualLN bias for full tokens
        num_heads: number of attention heads
        scale: QK scaling factor (typically head_dim**-0.5)
        window_size: window size for short-term attention (0 to disable)
        dp_rank: rank for dynamic projection (0 to disable)
        nglo: number of global tokens
        img_size: spatial size (sqrt of number of patch tokens)
        rpe_table: relative position encoding table (optional)
        rpe_index: relative position index (optional)

    Returns:
        out: [B, N, C]
    """
    B, N, C = x.shape
    N_feat = N - nglo

    # QKV projection
    qkv = F.linear(x, qkv_weight, qkv_bias)
    q, k, v = qkv.chunk(3, dim=-1)
    q = q.mul(scale)

    # DualLN on projected K, V
    k = F.layer_norm(k, (C,), full_ln_weight, full_ln_bias)
    v = F.layer_norm(v, (C,), full_ln_weight, full_ln_bias)

    # Handle global tokens
    if nglo > 0:
        q_cls, q = q[:, :nglo], q[:, nglo:]
        k_cls, k = k[:, :nglo], k[:, nglo:]
        v_cls, v = v[:, :nglo], v[:, nglo:]

        q_cls = q_cls.reshape(B, nglo, num_heads, C // num_heads).transpose(1, 2)
        k_cls = k_cls.reshape(B, nglo, num_heads, C // num_heads).transpose(1, 2)
        v_cls = v_cls.reshape(B, nglo, num_heads, C // num_heads).transpose(1, 2)

    q = q.reshape(B, N_feat, num_heads, C // num_heads).transpose(1, 2)
    k = k.reshape(B, N_feat, num_heads, C // num_heads).transpose(1, 2)
    v = v.reshape(B, N_feat, num_heads, C // num_heads).transpose(1, 2)

    # Long-range Attention: Dynamic Projection
    c_scores = None
    if dp_rank > 0:
        c_scores = F.linear(x[:, nglo:], dp_weight, dp_bias)
        c_scores = c_scores.transpose(1, 2).contiguous().view(B, num_heads, dp_rank, -1)
        c_scores = c_scores.softmax(dim=-1).to(x)

        k_lms = c_scores.matmul(k)
        k_lms = k_lms.transpose(1, 2).contiguous().view(B, dp_rank, -1)
        k_lms = F.layer_norm(k_lms, (C,), dp_ln_weight, dp_ln_bias)
        k_lms = k_lms.view(B, dp_rank, num_heads, -1).contiguous().permute(0, 2, 3, 1)

        dots_all = q.matmul(k_lms)

        if window_size > 0:
            dots_all = group_dots(dots_all, img_size, window_size)
    else:
        dots_all = None

    # Short-range Attention: Window Attention
    if window_size > 0:
        dots_win = compute_window_scores(
            q, k, img_size, window_size,
            rpe_table=rpe_table, rpe_index=rpe_index,
        )
        if dots_all is None:
            dots_all = dots_win
        else:
            dots_all = torch.cat([dots_all, dots_win], dim=-1)

    # Global token attention
    if nglo > 0:
        dots_q_cls = q.matmul(k_cls.transpose(-1, -2))
        if window_size > 0:
            dots_q_cls = group_dots(dots_q_cls, img_size, window_size)
        dots_all = torch.cat([dots_all, dots_q_cls], dim=-1)

    # Softmax
    attn = dots_all.softmax(dim=-1).to(x)

    # Aggregate values
    out = 0
    if window_size > 0:
        offset = max(0, dp_rank)
        kv_group_size = window_size
        total_win_size = max(1, window_size // 2) * 2 + kv_group_size
        attn_win = attn[:, :, :, :, :, offset:offset + total_win_size ** 2]
        out = out + compute_window_pv(attn_win, v, img_size, window_size)
        attn = ungroup_dots(attn, window_size)

    if dp_rank > 0:
        attn_lm = attn[:, :, :, :dp_rank]
        v_lms = c_scores.matmul(v).to(v).transpose(1, 2).contiguous().view(B, dp_rank, -1)
        v_lms = F.layer_norm(v_lms, (C,), dp_ln_weight, dp_ln_bias)
        v_lms = v_lms.view(B, dp_rank, num_heads, -1).contiguous().transpose(1, 2)
        out = out + attn_lm.matmul(v_lms)

    if nglo > 0:
        attn_cls = attn[:, :, :, -nglo:]
        out = out + attn_cls.matmul(v_cls)

        cls_inner = q_cls.matmul(k_cls.transpose(-1, -2))
        cls_dots = q_cls.matmul(k.transpose(-1, -2))
        cls_dots = torch.cat([cls_inner, cls_dots], dim=-1)
        cls_dots = cls_dots.softmax(dim=-1).to(x)
        cls_next = cls_dots[:, :, :, nglo:].matmul(v)
        cls_next = cls_next + cls_dots[:, :, :, :nglo].matmul(v_cls)

        out = torch.cat([cls_next, out], dim=2)

    out = out.transpose(1, 2).contiguous().view(B, N, -1)
    out = F.linear(out, proj_weight, proj_bias)
    return out


# ==========================================
# Model wrapper for end-to-end testing
# ==========================================

class Model(nn.Module):
    """End-to-end AttentionLS model wrapping the operator for testing."""

    def __init__(
        self,
        dim: int = 1280,
        num_heads: int = 16,
        qkv_bias: bool = False,
        qk_scale: float | None = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        rpe: bool = False,
        nglo: int = 1,
        dp_rank: int = 4,
        w: int = 2,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.nglo = nglo
        self.window_size = w
        self.dp_rank = dp_rank
        self.rpe = rpe

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

        if dp_rank > 0:
            self.to_dynamic_projection = nn.Linear(dim, dp_rank * num_heads)
        else:
            self.to_dynamic_projection = None

        self.dual_ln_dp = nn.LayerNorm(dim)
        self.dual_ln_full = nn.LayerNorm(dim)

        if rpe:
            w_pad = int(w * 0.5)
            self.local_relative_position_bias_table = nn.Parameter(
                torch.zeros(2 * (w + w_pad - 1) * (2 * w_pad + w + 1) + 1, num_heads)
            )
            nn.init.trunc_normal_(self.local_relative_position_bias_table, std=0.02)

            coords_h = torch.arange(-w_pad, w_pad + w)
            coords_w = torch.arange(-w_pad, w_pad + w)
            coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))
            coords = coords.view(2, (w + w_pad * 2) ** 2).transpose(0, 1).unsqueeze(0)
            q_coords_hw = torch.arange(0, w)
            q_coords = torch.stack(torch.meshgrid([q_coords_hw, q_coords_hw], indexing='ij'))
            q_coords = q_coords.view(2, w ** 2).transpose(0, 1).unsqueeze(1)
            relative_coords = q_coords - coords
            relative_coords += w_pad + w - 1
            relative_coords[:, :, 0] *= 2 * w_pad + w
            relative_position_index = relative_coords.sum(-1)
            self.register_buffer("relative_position_index", relative_position_index)

    def forward(self, x: torch.Tensor, img_size: int | None = None) -> torch.Tensor:
        """
        Args:
            x: [B, N, C] input, N = img_size*img_size + nglo
            img_size: spatial resolution. If None, derived as sqrt(N - nglo)
        """
        B, N, C = x.shape
        N_feat = N - self.nglo
        resolved_img_size = img_size if img_size is not None else int(math.sqrt(N_feat))

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.mul(self.scale)

        k = self.dual_ln_full(k)
        v = self.dual_ln_full(v)

        if self.nglo > 0:
            q_cls, q = q[:, :self.nglo], q[:, self.nglo:]
            k_cls, k = k[:, :self.nglo], k[:, self.nglo:]
            v_cls, v = v[:, :self.nglo], v[:, self.nglo:]
            q_cls = q_cls.reshape(B, self.nglo, self.num_heads, C // self.num_heads).transpose(1, 2)
            k_cls = k_cls.reshape(B, self.nglo, self.num_heads, C // self.num_heads).transpose(1, 2)
            v_cls = v_cls.reshape(B, self.nglo, self.num_heads, C // self.num_heads).transpose(1, 2)

        q = q.reshape(B, N_feat, self.num_heads, C // self.num_heads).transpose(1, 2)
        k = k.reshape(B, N_feat, self.num_heads, C // self.num_heads).transpose(1, 2)
        v = v.reshape(B, N_feat, self.num_heads, C // self.num_heads).transpose(1, 2)

        c_scores = None
        if self.dp_rank > 0:
            c_scores = (
                self.to_dynamic_projection(x[:, self.nglo:])
                .transpose(1, 2)
                .contiguous()
                .view(B, self.num_heads, self.dp_rank, -1)
            )
            c_scores = c_scores.softmax(dim=-1).to(x)

            k_lms = c_scores.matmul(k)
            k_lms = k_lms.transpose(1, 2).contiguous().view(B, self.dp_rank, -1)
            k_lms = (
                self.dual_ln_dp(k_lms)
                .view(B, self.dp_rank, self.num_heads, -1)
                .contiguous()
                .permute(0, 2, 3, 1)
            )
            dots_all = q.matmul(k_lms)

            if self.window_size > 0:
                dots_all = group_dots(dots_all, resolved_img_size, self.window_size)
        else:
            dots_all = None

        if self.window_size > 0:
            dots_win = compute_window_scores(
                q, k, resolved_img_size, self.window_size,
                rpe_table=self.local_relative_position_bias_table if self.rpe else None,
                rpe_index=self.relative_position_index if self.rpe else None,
            )
            if dots_all is None:
                dots_all = dots_win
            else:
                dots_all = torch.cat([dots_all, dots_win], dim=-1)

        if self.nglo > 0:
            dots_q_cls = q.matmul(k_cls.transpose(-1, -2))
            if self.window_size > 0:
                dots_q_cls = group_dots(dots_q_cls, resolved_img_size, self.window_size)
            dots_all = torch.cat([dots_all, dots_q_cls], dim=-1)

        attn = dots_all.softmax(dim=-1).to(x)
        attn = self.attn_drop(attn)

        out = 0
        if self.window_size > 0:
            offset = max(0, self.dp_rank)
            kv_group_size = self.window_size
            total_win_size = max(1, self.window_size // 2) * 2 + kv_group_size
            attn_win = attn[:, :, :, :, :, offset:offset + total_win_size ** 2]
            out = out + compute_window_pv(attn_win, v, resolved_img_size, self.window_size)
            attn = ungroup_dots(attn, self.window_size)

        if self.dp_rank > 0:
            attn_lm = attn[:, :, :, :self.dp_rank]
            v_lms = (
                c_scores.matmul(v)
                .to(v)
                .transpose(1, 2)
                .contiguous()
                .view(B, self.dp_rank, -1)
            )
            v_lms = (
                self.dual_ln_dp(v_lms)
                .view(B, self.dp_rank, self.num_heads, -1)
                .contiguous()
                .transpose(1, 2)
            )
            out = out + attn_lm.matmul(v_lms)

        if self.nglo > 0:
            attn_cls = attn[:, :, :, -self.nglo:]
            out = out + attn_cls.matmul(v_cls)

            cls_inner = q_cls.matmul(k_cls.transpose(-1, -2))
            cls_dots = q_cls.matmul(k.transpose(-1, -2))
            cls_dots = torch.cat([cls_inner, cls_dots], dim=-1)
            cls_dots = cls_dots.softmax(dim=-1).to(x)
            cls_next = cls_dots[:, :, :, self.nglo:].matmul(v)
            cls_next = cls_next + cls_dots[:, :, :, :self.nglo].matmul(v_cls)

            out = torch.cat([cls_next, out], dim=2)

        out = out.transpose(1, 2).contiguous().view(B, N, -1)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


# ==========================================
# Hyperparameters (matches Surya foundation model)
# ==========================================
GRID_SIZE = 16       # spatial grid size (16x16 = 256 patch tokens)
IMG_SIZE = GRID_SIZE * GRID_SIZE
EMBED_DIM = 1280    # matches surya.366m.v1.pt
NUM_HEADS = 16      # matches surya.366m.v1.pt
WINDOW_SIZE = 2     # window attention kernel size
DP_RANK = 4         # dynamic projection rank
NGLO = 0            # global token (CLS)
BATCH_SIZE = 1


def get_inputs():
    """
    Returns input tensors matching actual model execution shapes.

    Typical Surya-1.0 AttentionLS input:
      x: [B, N, C] where B=1, N=65536+1=65537 (256x256 grid + CLS), C=1280
      Reduced to a moderate size here for testability.
    """
    torch.manual_seed(42)
    N = IMG_SIZE * IMG_SIZE + NGLO  # 65536
    x = torch.randn(BATCH_SIZE, N, EMBED_DIM)
    return [x]


def get_init_inputs():
    """
    Returns init arguments matching Surya foundation model AttentionLS config.
    """
    return [EMBED_DIM, NUM_HEADS, False, None, 0.0, 0.0, False, NGLO, DP_RANK, WINDOW_SIZE]
