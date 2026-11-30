"""
DynamicLatentERA5ConditionFusion - concatenate CERRA latents with ERA5 condition.

From: deepr/model/conditional_ddpm.py:cDDPMPipeline.__call__

Core operation:
  1. Concatenate the current denoising latent and high-resolution ERA5 condition.
  2. Apply LMS scheduler input scaling with the active sigma.
  3. Return the two-channel tensor consumed by the denoising UNet.

Notes:
  - This mirrors the executed `DynamicLatentERA5ConditionFusion` range in the
    H200 full-pipeline profile with one inference step.
  - The scheduler object is removed; its executed `scale_model_input` math for
    `LMSDiscreteScheduler` is represented by an explicit sigma tensor.
  - Runtime shape is latents [2, 1, 160, 240] plus up_images [2, 1, 160, 240].
"""

import torch
import torch.nn as nn


# ==========================================
# Core dynamic_latent_era5_condition_fusion operator
# ==========================================
def dynamic_latent_era5_condition_fusion(
    latents: torch.Tensor,
    up_images: torch.Tensor,
    sigma: torch.Tensor,
) -> torch.Tensor:
    """Functional core. All inputs are explicit tensors; no self references."""
    fused = torch.cat([latents, up_images], dim=1)
    scale = torch.sqrt(sigma.to(device=fused.device, dtype=fused.dtype) ** 2 + 1.0)
    return fused / scale


# ==========================================
# Model wrapper for end-to-end testing
# ==========================================
class Model(nn.Module):
    def __init__(self, sigma: float):
        super().__init__()
        self.register_buffer("sigma", torch.tensor(float(sigma)))

    def forward(self, latents: torch.Tensor, up_images: torch.Tensor) -> torch.Tensor:
        return dynamic_latent_era5_condition_fusion(latents, up_images, self.sigma)


# ==========================================
# Hyperparameters & Data Generation
# ==========================================
B = 2
LATENT_CHANNELS = 1
CONDITION_CHANNELS = 1
HEIGHT = 160
WIDTH = 240
SIGMA = 157.4072723388672  # LMSDiscreteScheduler sigma for steps=1, timestep 999.


def get_inputs():
    """Tensors fed into Model.forward(...). Returns a list."""
    torch.manual_seed(42)
    latents = torch.randn(B, LATENT_CHANNELS, HEIGHT, WIDTH)
    up_images = torch.randn(B, CONDITION_CHANNELS, HEIGHT, WIDTH)
    return [latents, up_images]


def get_init_inputs():
    """Args for Model(...). Returns a list in positional order."""
    return [SIGMA]
