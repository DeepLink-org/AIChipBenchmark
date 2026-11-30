"""
StaticCovariateStack - build high-resolution static covariates for downscaling.

From: deepr/data/configuration.py:DataConfiguration.get_static_features
From: deepr/data/configuration.py:DataConfiguration.get_static_label
From: deepr/workflow.py:MainPipeline.define_aux_data
From: deepr/model/nn_trainer.py:train_nn

Core operation:
  1. Convert a land-sea mask to a binary channel with threshold 0.5.
  2. Normalize an orography channel by its spatial mean and standard deviation.
  3. Stack the static channels and expand them over the runtime batch dimension.

Notes:
  - The source loads these arrays with xarray and stores them as auxiliary data.
    This extraction keeps the tensor path used before passing `covariables` into
    models such as `ConvSwin2SR`.
  - Runtime high-resolution CERRA covariates use shape [160, 240].
"""

import torch
import torch.nn as nn


# ==========================================
# Helper functions
# ==========================================
def _as_hw(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 2:
        return x
    if x.dim() == 3 and x.shape[0] == 1:
        return x[0]
    raise ValueError("Expected a [H, W] tensor or a single-channel [1, H, W] tensor.")


# ==========================================
# Core static_covariate_stack operator
# ==========================================
def static_covariate_stack(
    land_mask: torch.Tensor,
    orography: torch.Tensor,
    batch_size: int,
    threshold: float,
    normalize_orography: bool,
) -> torch.Tensor:
    """Functional core. All inputs are explicit tensors; no self references."""
    land_mask = _as_hw(land_mask)
    orography = _as_hw(orography)

    lsm = (land_mask > threshold).to(dtype=orography.dtype)
    if normalize_orography:
        orog_std = orography.std().clamp_min(torch.finfo(orography.dtype).eps)
        orography = (orography - orography.mean()) / orog_std

    covars = torch.stack([lsm, orography], dim=0)
    return covars.unsqueeze(0).expand(batch_size, -1, -1, -1).contiguous()


# ==========================================
# Model wrapper for end-to-end testing
# ==========================================
class Model(nn.Module):
    def __init__(
        self,
        batch_size: int,
        threshold: float = 0.5,
        normalize_orography: bool = True,
    ):
        super().__init__()
        self.batch_size = batch_size
        self.threshold = threshold
        self.normalize_orography = normalize_orography

    def forward(
        self,
        land_mask: torch.Tensor,
        orography: torch.Tensor,
    ) -> torch.Tensor:
        return static_covariate_stack(
            land_mask,
            orography,
            self.batch_size,
            self.threshold,
            self.normalize_orography,
        )


# ==========================================
# Hyperparameters & Data Generation
# ==========================================
B = 2
HEIGHT = 160
WIDTH = 240
THRESHOLD = 0.5
NORMALIZE_OROGRAPHY = True


def get_inputs():
    """Tensors fed into Model.forward(...). Returns a list."""
    torch.manual_seed(42)
    land_mask = torch.rand(HEIGHT, WIDTH)
    orography = torch.randn(HEIGHT, WIDTH) * 400.0 + 750.0
    return [land_mask, orography]


def get_init_inputs():
    """Args for Model(...). Returns a list in positional order."""
    return [B, THRESHOLD, NORMALIZE_OROGRAPHY]
