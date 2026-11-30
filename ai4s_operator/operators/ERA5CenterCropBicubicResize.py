"""
ERA5CenterCropBicubicResize - ERA5 low-resolution crop resized to CERRA grid.

From: deepr/model/nn_trainer.py:save_samples
From: deepr/model/nn_trainer.py:train_nn
From: deepr/validation/nn_performance_metrics.py:compute_model_and_baseline_errors
From: deepr/validation/generate_data.py:predict_xr

Core operation:
  1. Drop the six-cell low-resolution boundary halo from ERA5.
  2. Bicubic-interpolate the centered low-resolution patch by a factor of five.
  3. Return a high-resolution CERRA-shaped baseline tensor.

Notes:
  - This captures the common baseline path `era5[..., 6:-6, 6:-6]` followed by
    `torch.nn.functional.interpolate(..., scale_factor=5, mode="bicubic")`.
  - Runtime sample data uses ERA5 shape [B, 1, 44, 60], which crops to
    [B, 1, 32, 48] and resizes to CERRA shape [B, 1, 160, 240].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# Core era5_center_crop_bicubic_resize operator
# ==========================================
def era5_center_crop_bicubic_resize(
    x: torch.Tensor,
    crop_lat: int,
    crop_lon: int,
    scale_factor: int,
    mode: str,
) -> torch.Tensor:
    """Functional core. All inputs are explicit tensors; no self references."""
    right_lat = -crop_lat if crop_lat > 0 else None
    right_lon = -crop_lon if crop_lon > 0 else None
    x = x[..., crop_lat:right_lat, crop_lon:right_lon]
    return F.interpolate(x, scale_factor=scale_factor, mode=mode)


# ==========================================
# Model wrapper for end-to-end testing
# ==========================================
class Model(nn.Module):
    def __init__(
        self,
        crop_lat: int = 6,
        crop_lon: int = 6,
        scale_factor: int = 5,
        mode: str = "bicubic",
    ):
        super().__init__()
        self.crop_lat = crop_lat
        self.crop_lon = crop_lon
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return era5_center_crop_bicubic_resize(
            x,
            self.crop_lat,
            self.crop_lon,
            self.scale_factor,
            self.mode,
        )


# ==========================================
# Hyperparameters & Data Generation
# ==========================================
B = 2
CHANNELS = 1
ERA5_HEIGHT = 44
ERA5_WIDTH = 60
CROP_LAT = 6
CROP_LON = 6
SCALE_FACTOR = 5
MODE = "bicubic"


def get_inputs():
    """Tensors fed into Model.forward(...). Returns a list."""
    torch.manual_seed(42)
    return [torch.randn(B, CHANNELS, ERA5_HEIGHT, ERA5_WIDTH)]


def get_init_inputs():
    """Args for Model(...). Returns a list in positional order."""
    return [CROP_LAT, CROP_LON, SCALE_FACTOR, MODE]
