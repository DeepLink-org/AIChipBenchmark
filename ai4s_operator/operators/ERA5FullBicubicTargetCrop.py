"""
ERA5FullBicubicTargetCrop - resize full ERA5 input and center-crop to CERRA.

From: deepr/model/conditional_ddpm.py:cDDPMPipeline

Core operation:
  1. Bicubic-interpolate the full low-resolution ERA5 condition by factor five.
  2. Compute the centered high-resolution crop needed for the target CERRA shape.
  3. Return the crop used as the DDPM high-resolution conditioning image.

Notes:
  - This mirrors the diffusion path where the full ERA5 image is resized before
    center cropping to `unet.config.sample_size`.
  - Runtime sample data uses ERA5 shape [B, 1, 44, 60], which resizes to
    [B, 1, 220, 300] and center-crops to [B, 1, 160, 240].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# Core era5_full_bicubic_target_crop operator
# ==========================================
def era5_full_bicubic_target_crop(
    x: torch.Tensor,
    target_height: int,
    target_width: int,
    scale_factor: int,
    mode: str,
) -> torch.Tensor:
    """Functional core. All inputs are explicit tensors; no self references."""
    x = F.interpolate(x, scale_factor=scale_factor, mode=mode)
    crop_lat = (x.shape[-2] - target_height) // 2
    crop_lon = (x.shape[-1] - target_width) // 2
    right_lat = None if crop_lat == 0 else -crop_lat
    right_lon = None if crop_lon == 0 else -crop_lon
    return x[..., crop_lat:right_lat, crop_lon:right_lon]


# ==========================================
# Model wrapper for end-to-end testing
# ==========================================
class Model(nn.Module):
    def __init__(
        self,
        target_height: int,
        target_width: int,
        scale_factor: int = 5,
        mode: str = "bicubic",
    ):
        super().__init__()
        self.target_height = target_height
        self.target_width = target_width
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return era5_full_bicubic_target_crop(
            x,
            self.target_height,
            self.target_width,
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
TARGET_HEIGHT = 160
TARGET_WIDTH = 240
SCALE_FACTOR = 5
MODE = "bicubic"


def get_inputs():
    """Tensors fed into Model.forward(...). Returns a list."""
    torch.manual_seed(42)
    return [torch.randn(B, CHANNELS, ERA5_HEIGHT, ERA5_WIDTH)]


def get_init_inputs():
    """Args for Model(...). Returns a list in positional order."""
    return [TARGET_HEIGHT, TARGET_WIDTH, SCALE_FACTOR, MODE]
