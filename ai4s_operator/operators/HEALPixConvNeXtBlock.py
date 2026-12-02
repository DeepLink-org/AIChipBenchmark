"""
HEALPixConvNeXtBlock - DLESyM ConvNeXt block with HEALPix padded convolutions.

From: physicsnemo/models/dlwp_healpix/layers/healpix_blocks.py:ConvNeXtBlock
From: physicsnemo/nn/module/hpx/layers.py:HEALPixLayer
From: physicsnemo/nn/module/hpx/padding.py:HEALPixPadding

Core operation:
  1. Optional 1x1 skip projection
  2. HEALPixPadding + 3x3 Conv2d from input channels to latent*upscale channels
  3. CappedGELU activation
  4. HEALPixPadding + 3x3 Conv2d at latent*upscale channels
  5. CappedGELU activation
  6. 1x1 Conv2d projection to output channels
  7. Add skip branch

Notes:
  - Extracts the DLESyM atmosphere ConvNeXtBlock path using the fallback
    HEALPixPadding implementation.
  - Drops hydra, physicsnemo wrappers, NVTX, channels-last support, and the
    unused n_layers argument.
  - Default shape matches the hottest traced block:
    decoder.decoder.0.conv starts from [12, 21, 64, 64], expands to
    544 channels, then projects to 136 channels.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# Helper functions extracted from HEALPixPadding and CappedGELU
# ==========================================

def _unfold_faces(x: torch.Tensor, num_faces: int = 12) -> torch.Tensor:
    batch_faces, channels, height, width = x.shape
    batch = batch_faces // num_faces
    return x.reshape(batch, num_faces, channels, height, width)


def _fold_faces(x: torch.Tensor) -> torch.Tensor:
    batch, faces, channels, height, width = x.shape
    return x.reshape(batch * faces, channels, height, width)


def _top_left_corner(top: torch.Tensor, left: torch.Tensor, p: int) -> torch.Tensor:
    ret = torch.zeros_like(top)[..., :p, :p]
    ret[..., -1, -1] = 0.5 * top[..., -1, 0] + 0.5 * left[..., 0, -1]

    for i in range(1, p):
        ret[..., -i - 1, -i:] = top[..., -i - 1, :i]
        ret[..., -i:, -i - 1] = left[..., :i, -i - 1]
        ret[..., -i - 1, -i - 1] = (
            0.5 * top[..., -i - 1, 0] + 0.5 * left[..., 0, -i - 1]
        )

    return ret


def _bottom_right_corner(bottom: torch.Tensor, right: torch.Tensor, p: int) -> torch.Tensor:
    ret = torch.zeros_like(bottom)[..., :p, :p]
    ret[..., 0, 0] = 0.5 * bottom[..., 0, -1] + 0.5 * right[..., -1, 0]

    for i in range(1, p):
        ret[..., :i, i] = right[..., -i:, i]
        ret[..., i, :i] = bottom[..., i, -i:]
        ret[..., i, i] = 0.5 * bottom[..., i, -1] + 0.5 * right[..., -1, i]

    return ret


def _pad_north(c, t, tl, lft, bl, b, br, rgt, tr, p):
    d = (-2, -1)
    c = torch.cat((t.rot90(1, d)[..., -p:, :], c, b[..., :p, :]), dim=-2)
    left = torch.cat(
        (
            tl.rot90(2, d)[..., -p:, -p:],
            lft.rot90(-1, d)[..., -p:],
            bl[..., :p, -p:],
        ),
        dim=-2,
    )
    right = torch.cat((tr[..., -p:, :p], rgt[..., :p], br[..., :p, :p]), dim=-2)
    return torch.cat((left, c, right), dim=-1)


def _pad_equator(c, t, tl, lft, bl, b, br, rgt, tr, p):
    c = torch.cat((t[..., -p:, :], c, b[..., :p, :]), dim=-2)
    left = torch.cat((tl[..., -p:, -p:], lft[..., -p:], bl[..., :p, -p:]), dim=-2)
    right = torch.cat((tr[..., -p:, :p], rgt[..., :p], br[..., :p, :p]), dim=-2)
    return torch.cat((left, c, right), dim=-1)


def _pad_south(c, t, tl, lft, bl, b, br, rgt, tr, p):
    d = (-2, -1)
    c = torch.cat((t[..., -p:, :], c, b.rot90(1, d)[..., :p, :]), dim=-2)
    left = torch.cat((tl[..., -p:, -p:], lft[..., -p:], bl[..., :p, -p:]), dim=-2)
    right = torch.cat(
        (tr[..., -p:, :p], rgt.rot90(-1, d)[..., :p], br.rot90(2, d)[..., :p, :p]),
        dim=-2,
    )
    return torch.cat((left, c, right), dim=-1)


def healpix_padding(x: torch.Tensor, padding: int) -> torch.Tensor:
    data = _unfold_faces(x)
    f00, f01, f02, f03, f04, f05, f06, f07, f08, f09, f10, f11 = [
        torch.squeeze(face, dim=1)
        for face in torch.split(tensor=data, split_size_or_sections=1, dim=1)
    ]

    p00 = _pad_north(f00, f01, f02, f03, f03, f04, f08, f05, f01, padding)
    p01 = _pad_north(f01, f02, f03, f00, f00, f05, f09, f06, f02, padding)
    p02 = _pad_north(f02, f03, f00, f01, f01, f06, f10, f07, f03, padding)
    p03 = _pad_north(f03, f00, f01, f02, f02, f07, f11, f04, f00, padding)

    p04 = _pad_equator(f04, f00, _top_left_corner(f00, f03, padding), f03, f07, f11,
                       _bottom_right_corner(f11, f08, padding), f08, f05, padding)
    p05 = _pad_equator(f05, f01, _top_left_corner(f01, f00, padding), f00, f04, f08,
                       _bottom_right_corner(f08, f09, padding), f09, f06, padding)
    p06 = _pad_equator(f06, f02, _top_left_corner(f02, f01, padding), f01, f05, f09,
                       _bottom_right_corner(f09, f10, padding), f10, f07, padding)
    p07 = _pad_equator(f07, f03, _top_left_corner(f03, f02, padding), f02, f06, f10,
                       _bottom_right_corner(f10, f11, padding), f11, f04, padding)

    p08 = _pad_south(f08, f05, f00, f04, f11, f11, f10, f09, f09, padding)
    p09 = _pad_south(f09, f06, f01, f05, f08, f08, f11, f10, f10, padding)
    p10 = _pad_south(f10, f07, f02, f06, f09, f09, f08, f11, f11, padding)
    p11 = _pad_south(f11, f04, f03, f07, f10, f10, f09, f08, f08, padding)

    padded = torch.stack(
        (p00, p01, p02, p03, p04, p05, p06, p07, p08, p09, p10, p11),
        dim=1,
    )
    return _fold_faces(padded)


def _healpix_conv2d(x, weight, bias, padding, dilation=1):
    x = healpix_padding(x, padding=padding)
    return F.conv2d(x, weight, bias, stride=1, padding=0, dilation=dilation)


def _capped_gelu(x: torch.Tensor, cap: torch.Tensor) -> torch.Tensor:
    x = F.gelu(x)
    return torch.minimum(x, cap.to(device=x.device, dtype=x.dtype))


# ==========================================
# Core HEALPixConvNeXtBlock operator (explicit tensors)
# ==========================================

def healpix_convnext_block(
    x: torch.Tensor,
    conv0_weight: torch.Tensor,
    conv0_bias: torch.Tensor,
    conv1_weight: torch.Tensor,
    conv1_bias: torch.Tensor,
    conv2_weight: torch.Tensor,
    conv2_bias: torch.Tensor,
    skip_weight: torch.Tensor | None,
    skip_bias: torch.Tensor | None,
    cap: torch.Tensor,
    padding: int,
    dilation: int,
) -> torch.Tensor:
    """DLESyM ConvNeXtBlock with HEALPix-padded 3x3 convolutions."""
    if skip_weight is None:
        skip = x
    else:
        skip = F.conv2d(x, skip_weight, skip_bias, stride=1, padding=0)

    y = _healpix_conv2d(x, conv0_weight, conv0_bias, padding, dilation=dilation)
    y = _capped_gelu(y, cap)
    y = _healpix_conv2d(y, conv1_weight, conv1_bias, padding, dilation=dilation)
    y = _capped_gelu(y, cap)
    y = F.conv2d(y, conv2_weight, conv2_bias, stride=1, padding=0)
    return skip + y


# ==========================================
# Model wrapper for end-to-end testing
# ==========================================

class Model(nn.Module):
    def __init__(
        self,
        in_channels: int = 21,
        latent_channels: int = 136,
        out_channels: int = 136,
        kernel_size: int = 3,
        dilation: int = 1,
        upscale_factor: int = 4,
        cap_value: float = 1.0,
        bias: bool = True,
    ):
        super().__init__()
        hidden_channels = int(latent_channels * upscale_factor)
        padding = ((kernel_size - 1) // 2) * dilation

        self.padding = padding
        self.dilation = dilation
        self.register_buffer("cap", torch.tensor(cap_value, dtype=torch.float32))

        self.conv0 = nn.Conv2d(
            in_channels,
            hidden_channels,
            kernel_size=kernel_size,
            padding=0,
            dilation=dilation,
            bias=bias,
        )
        self.conv1 = nn.Conv2d(
            hidden_channels,
            hidden_channels,
            kernel_size=kernel_size,
            padding=0,
            dilation=dilation,
            bias=bias,
        )
        self.conv2 = nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=bias)

        if in_channels == out_channels:
            self.skip = None
        else:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.skip is None:
            skip_weight = None
            skip_bias = None
        else:
            skip_weight = self.skip.weight
            skip_bias = self.skip.bias

        return healpix_convnext_block(
            x=x,
            conv0_weight=self.conv0.weight,
            conv0_bias=self.conv0.bias,
            conv1_weight=self.conv1.weight,
            conv1_bias=self.conv1.bias,
            conv2_weight=self.conv2.weight,
            conv2_bias=self.conv2.bias,
            skip_weight=skip_weight,
            skip_bias=skip_bias,
            cap=self.cap,
            padding=self.padding,
            dilation=self.dilation,
        )


# ==========================================
# Hyperparameters & Data Generation
# ==========================================

B = 1
FACES = 12
IN_CHANNELS = 21          # DLESyM trace: decoder.decoder.0.conv input channels
LATENT_CHANNELS = 136     # hidden = latent * upscale = 544
OUT_CHANNELS = 136
H = 64
W = 64
KERNEL_SIZE = 3
DILATION = 1
UPSCALE_FACTOR = 4
CAP_VALUE = 1.0
BIAS = True



PROFILES = {
    "default-small": {'LATENT_CHANNELS': 16, 'OUT_CHANNELS': 16, 'H': 16, 'W': 16},
    "source-shape": {'LATENT_CHANNELS': LATENT_CHANNELS, 'OUT_CHANNELS': OUT_CHANNELS, 'H': H, 'W': W},
}
DEFAULT_PROFILE = "default-small"


def get_profile(profile_name=None):
    profile_name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[profile_name])
    except KeyError as exc:
        raise ValueError(f"unknown profile {profile_name!r}; choose from {tuple(PROFILES)}") from exc


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    H = profile['H']
    W = profile['W']
    torch.manual_seed(42)
    x = torch.randn(B * FACES, IN_CHANNELS, H, W)
    return [x]


def get_init_inputs(profile_name=None):
    profile = get_profile(profile_name)
    LATENT_CHANNELS = profile['LATENT_CHANNELS']
    OUT_CHANNELS = profile['OUT_CHANNELS']
    return [
        IN_CHANNELS,
        LATENT_CHANNELS,
        OUT_CHANNELS,
        KERNEL_SIZE,
        DILATION,
        UPSCALE_FACTOR,
        CAP_VALUE,
        BIAS,
    ]
