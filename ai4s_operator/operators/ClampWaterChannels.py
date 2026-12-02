"""
ClampWaterChannels - smooth positive clamp on water-specific output channels.

From: makani/models/networks/fourcastnet3.py:_soft_clamp, clamp_water_channels

Core operation:
  1. For water channels (tcwv, q*, r*), apply _soft_clamp to enforce positivity
  2. If normalization params are registered on the model, compute
     offset = means / stds and run _soft_clamp(x + offset) - offset
     so the clamp is performed in unnormalized space then re-normalized.
  3. index_copy the clamped slices back into the full output tensor.

Note on torch.compile:
  The original _soft_clamp is decorated with @torch.compile in fourcastnet3.py.
  We drop the decorator here to match the form-only convention of the other
  files under process/ (SpectralGatingNetwork.py / AttentionLS.py); add it back
  if you want to test the inductor-fused kernel directly.
"""

import torch
import torch.nn as nn


# ==========================================
# Core clamp_water operator (explicit tensors)
# ==========================================

def _soft_clamp(x: torch.Tensor, offset: torch.Tensor | float = 0.0) -> torch.Tensor:
    """
    Smooth lower-bound positive activation: piecewise quadratic-to-linear.

    f(x) = 0                    if x <= 0
         = x**2                 if 0 < x < 0.5
         = x - 0.25             if x >= 0.5

    offset: optional pre-shift (broadcastable to x). When the input is in
            normalized space, pass offset = means/stds so the clamp acts on
            the unnormalized values and then we subtract offset to return.
    """
    x = x + offset
    y = torch.where(x > 0.0, x ** 2, 0.0)
    y = torch.where(x >= 0.5, x - 0.25, y)
    return y


def clamp_water(
    x: torch.Tensor,
    water_channels: torch.Tensor,
    means: torch.Tensor | None = None,
    stds: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Clamp water-specific channels with a smooth positive activation.

    Args:
        x:               [..., C, H, W]  decoder output. Channel dim is -3.
        water_channels:  [Wc] long tensor of water channel indices into C.
        means:           [C] normalization means (optional, per-channel).
        stds:            [C] normalization stds  (optional, per-channel).

    Returns:
        same shape as x with water_channels slices replaced by clamped values.
    """
    if water_channels.numel() == 0:
        return x

    if means is not None and stds is not None:
        offset = (means[water_channels] / stds[water_channels]).to(x.dtype).view(1, -1, 1, 1)
        w = _soft_clamp(x[..., water_channels, :, :], offset=offset) - offset
    else:
        w = _soft_clamp(x[..., water_channels, :, :])

    x = x.index_copy(-3, water_channels, w.to(x.dtype))
    return x


# ==========================================
# Model wrapper for end-to-end testing
# ==========================================

class Model(nn.Module):
    """Wrapper matching the FCN3 clamp_water_channels usage."""

    def __init__(
        self,
        n_out_chans: int = 72,
        water_channels: list[int] | None = None,
        with_normalization: bool = True,
    ):
        super().__init__()
        if water_channels is None:
            # FCN3 default channel layout under the profile yaml:
            #   tcwv at index 6, q50..q1000 at indices 59..71  -> 14 water channels
            water_channels = [6] + list(range(59, 72))
        self.register_buffer(
            "water_channels", torch.tensor(water_channels, dtype=torch.long), persistent=False
        )
        self.with_normalization = with_normalization
        if with_normalization:
            # The runtime model receives means/stds from get_data_normalization()
            # for each channel. For water channels (minmax), bias = (max+min)/2,
            # scale = (max-min)/2. We use representative non-trivial values so
            # the offset path is exercised end to end.
            means = torch.zeros(n_out_chans)
            stds = torch.ones(n_out_chans)
            means[water_channels] = 0.3
            stds[water_channels] = 1.5
            self.register_buffer("normalization_means", means)
            self.register_buffer("normalization_stds", stds)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.with_normalization:
            return clamp_water(
                x,
                water_channels=self.water_channels,
                means=self.normalization_means,
                stds=self.normalization_stds,
            )
        return clamp_water(x, water_channels=self.water_channels)


# ==========================================
# Hyperparameters & Data Generation
# ==========================================
#
# Resolved from profile_fixture/fcn3_profile.yaml + makani fcn3 source:
#   img_shape_x = 721, img_shape_y = 1440          -> H, W
#   len(channel_names)  = 72                       -> n_out_chans (= C)
#   tcwv idx 6, q50..q1000 idx 59..71              -> water_channels (14 entries)
#   ensemble_size = 1, batch_size = 1              -> B
#   normalization = {tcwv: minmax, q*: minmax}     -> with_normalization = True
#
# Tensor entering clamp_water_channels at fourcastnet3.py:847 is the decoder
# output before the residual big-skip path (big_skip is False in this yaml).

B = 1
C = 72                  # n_out_chans
H = 721                 # latitude  (img_shape_x)
W = 1440                # longitude (img_shape_y)
WATER_CHANNELS = [6] + list(range(59, 72))   # 14 indices: tcwv + q50..q1000



PROFILES = {
    "default-small": {'H': 73, 'W': 144},
    "source-shape": {'H': H, 'W': W},
}
DEFAULT_PROFILE = "default-small"


def get_profile(profile_name=None):
    profile_name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[profile_name])
    except KeyError as exc:
        raise ValueError(f"unknown profile {profile_name!r}; choose from {tuple(PROFILES)}") from exc


def get_inputs(profile_name=None):
    """Return inputs matching the FCN3 decoder output entering clamp_water_channels."""
    profile = get_profile(profile_name)
    H = profile['H']
    W = profile['W']
    torch.manual_seed(42)
    x = torch.randn(B, C, H, W)
    return [x]


def get_init_inputs(profile_name=None):
    get_profile(profile_name)
    return [C, WATER_CHANNELS, True]
