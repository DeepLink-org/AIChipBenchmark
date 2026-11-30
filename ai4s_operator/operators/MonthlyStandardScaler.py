"""
MonthlyStandardScaler - apply or invert monthly climatological standard scaling.

From: deepr/data/scaler.py:XarrayStandardScaler.apply_scaler
From: deepr/data/scaler.py:XarrayStandardScaler.apply_inverse_scaler

Core operation:
  1. Convert each sample month in [1, 12] to a zero-based lookup index.
  2. Gather monthly mean and standard deviation tensors.
  3. Apply `(data - mean) / std`, or invert with `data * std + mean`.

Notes:
  - The source stores monthly parameters in xarray objects. This extraction keeps
    only the tensor math that affects GPU kernels during training/inference.
  - Domain-wise scaling uses [12, C, 1, 1] monthly parameters; pixel-wise scaling
    can use [12, C, H, W] with the same functional core.
"""

import torch
import torch.nn as nn


# ==========================================
# Core monthly_standard_scale operator
# ==========================================
def monthly_standard_scale(
    data: torch.Tensor,
    months: torch.Tensor,
    monthly_mean: torch.Tensor,
    monthly_std: torch.Tensor,
    inverse: bool,
) -> torch.Tensor:
    """Functional core. All inputs are explicit tensors; no self references."""
    month_index = months.to(device=data.device, dtype=torch.long).view(-1) - 1
    mean = monthly_mean.to(device=data.device, dtype=data.dtype)[month_index]
    std = monthly_std.to(device=data.device, dtype=data.dtype)[month_index]
    if inverse:
        return data * std + mean
    return (data - mean) / std


# ==========================================
# Model wrapper for end-to-end testing
# ==========================================
class Model(nn.Module):
    def __init__(
        self,
        channels: int,
        height: int,
        width: int,
        pixel_wise: bool = False,
        inverse: bool = False,
    ):
        super().__init__()
        self.inverse = inverse
        if pixel_wise:
            shape = (12, channels, height, width)
        else:
            shape = (12, channels, 1, 1)
        self.register_buffer("monthly_mean", torch.randn(shape))
        self.register_buffer("monthly_std", torch.rand(shape) + 0.5)

    def forward(self, data: torch.Tensor, months: torch.Tensor) -> torch.Tensor:
        return monthly_standard_scale(
            data,
            months,
            self.monthly_mean,
            self.monthly_std,
            self.inverse,
        )


# ==========================================
# Hyperparameters & Data Generation
# ==========================================
B = 2
CHANNELS = 1
HEIGHT = 160
WIDTH = 240
PIXEL_WISE = False
INVERSE = False


def get_inputs():
    """Tensors fed into Model.forward(...). Returns a list."""
    torch.manual_seed(42)
    return [
        torch.randn(B, CHANNELS, HEIGHT, WIDTH),
        torch.tensor([1, 2], dtype=torch.long),
    ]


def get_init_inputs():
    """Args for Model(...). Returns a list in positional order."""
    return [CHANNELS, HEIGHT, WIDTH, PIXEL_WISE, INVERSE]
