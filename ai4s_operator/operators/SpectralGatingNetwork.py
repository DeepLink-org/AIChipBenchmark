"""
Spectral Gating Network (FFT-based frequency-domain gating)

From: surya/models/spectformer.py:SpectralGatingNetwork

Core operation:
  1. Reshape (B, N, C) -> (B, a, b, C)
  2. rfft2 along spatial dims -> complex frequency domain
  3. Element-wise multiply with learned complex weight
  4. irfft2 back to spatial domain
  5. Reshape back to (B, N, C)
"""

import math
import torch
import torch.nn as nn


def spectral_gating(
    x: torch.Tensor,
    complex_weight: torch.Tensor,
    spatial_size: tuple | None = None,
) -> torch.Tensor:
    """
    Args:
        x: [B, N, C] input features
        complex_weight: [h, w, dim, 2] complex weight stored as (real, imag) in last dim.
            h should equal the spatial height (a), w should equal a//2+1.
        spatial_size: optional (a, b) tuple. If None, computed as a=b=sqrt(N).
    Returns:
        [B, N, C] gated features
    """
    B, N, C = x.shape
    if spatial_size is None:
        a = b = int(math.sqrt(N))
    else:
        a, b = spatial_size

    x = x.view(B, a, b, C)

    dtype = x.dtype
    x = x.to(torch.float32)
    x = torch.fft.rfft2(x, dim=(1, 2), norm="ortho")
    weight = torch.view_as_complex(complex_weight.to(torch.float32))
    x = x * weight
    x = torch.fft.irfft2(x, s=(a, b), dim=(1, 2), norm="ortho")
    x = x.to(dtype)

    x = x.reshape(B, N, C)
    return x


class Model(nn.Module):
    def __init__(self, dim: int = 1024, h: int = 512, w: int = 257):
        super().__init__()
        self.h = h
        self.w = w
        self.dim = dim
        self.complex_weight = nn.Parameter(torch.randn(h, w, dim, 2) * 0.02)

    def forward(self, x: torch.Tensor, spatial_size: tuple | None = None) -> torch.Tensor:
        return spectral_gating(
            x=x,
            complex_weight=self.complex_weight,
            spatial_size=spatial_size,
        )


# ==========================================
# Hyperparameters & Data Generation
# ==========================================

B = 1
H = 256
W = 129             # H // 2 + 1
DIM = 1280
N = H * H


def get_inputs():
    torch.manual_seed(42)
    x = torch.randn(B, N, DIM)
    return [x]


def get_init_inputs():
    return [DIM, H, W]
