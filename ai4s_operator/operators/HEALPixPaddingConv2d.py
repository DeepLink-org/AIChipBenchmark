"""
HEALPixPaddingConv2d - HEALPix neighbor padding followed by Conv2d.

From: physicsnemo/nn/module/hpx/layers.py:HEALPixLayer
From: physicsnemo/nn/module/hpx/padding.py:HEALPixPadding

Core operation:
  1. Unfold folded HEALPix tensor [B*12, C, H, W] into [B, 12, C, H, W]
  2. Split the 12 faces and assemble neighbor-aware padded faces
  3. Fold back to [B*12, C, H+2p, W+2p]
  4. Apply torch Conv2d with padding=0

Notes:
  - Extracts the fallback Python/Torch HEALPixPadding path used when
    enable_healpixpad=False or earth2grid padding is unavailable.
  - Drops physicsnemo, jaxtyping, NVTX, and channels-last support.
  - DLESyM trace hotspot uses folded face tensors such as
    [12, 544, 64, 64] -> [12, 544, 66, 66] before a 3x3 Conv2d.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# Helper functions extracted from HEALPixPadding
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


def _pad_north(
    c: torch.Tensor,
    t: torch.Tensor,
    tl: torch.Tensor,
    lft: torch.Tensor,
    bl: torch.Tensor,
    b: torch.Tensor,
    br: torch.Tensor,
    rgt: torch.Tensor,
    tr: torch.Tensor,
    p: int,
) -> torch.Tensor:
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


def _pad_equator(
    c: torch.Tensor,
    t: torch.Tensor,
    tl: torch.Tensor,
    lft: torch.Tensor,
    bl: torch.Tensor,
    b: torch.Tensor,
    br: torch.Tensor,
    rgt: torch.Tensor,
    tr: torch.Tensor,
    p: int,
) -> torch.Tensor:
    c = torch.cat((t[..., -p:, :], c, b[..., :p, :]), dim=-2)
    left = torch.cat((tl[..., -p:, -p:], lft[..., -p:], bl[..., :p, -p:]), dim=-2)
    right = torch.cat((tr[..., -p:, :p], rgt[..., :p], br[..., :p, :p]), dim=-2)
    return torch.cat((left, c, right), dim=-1)


def _pad_south(
    c: torch.Tensor,
    t: torch.Tensor,
    tl: torch.Tensor,
    lft: torch.Tensor,
    bl: torch.Tensor,
    b: torch.Tensor,
    br: torch.Tensor,
    rgt: torch.Tensor,
    tr: torch.Tensor,
    p: int,
) -> torch.Tensor:
    d = (-2, -1)
    c = torch.cat((t[..., -p:, :], c, b.rot90(1, d)[..., :p, :]), dim=-2)

    left = torch.cat((tl[..., -p:, -p:], lft[..., -p:], bl[..., :p, -p:]), dim=-2)
    right = torch.cat(
        (tr[..., -p:, :p], rgt.rot90(-1, d)[..., :p], br.rot90(2, d)[..., :p, :p]),
        dim=-2,
    )
    return torch.cat((left, c, right), dim=-1)


def healpix_padding(x: torch.Tensor, padding: int) -> torch.Tensor:
    """Reference HEALPix padding for folded tensors [B*12, C, H, W]."""
    data = _unfold_faces(x)
    f00, f01, f02, f03, f04, f05, f06, f07, f08, f09, f10, f11 = [
        torch.squeeze(face, dim=1)
        for face in torch.split(tensor=data, split_size_or_sections=1, dim=1)
    ]

    p00 = _pad_north(f00, f01, f02, f03, f03, f04, f08, f05, f01, padding)
    p01 = _pad_north(f01, f02, f03, f00, f00, f05, f09, f06, f02, padding)
    p02 = _pad_north(f02, f03, f00, f01, f01, f06, f10, f07, f03, padding)
    p03 = _pad_north(f03, f00, f01, f02, f02, f07, f11, f04, f00, padding)

    p04 = _pad_equator(
        f04,
        f00,
        _top_left_corner(f00, f03, padding),
        f03,
        f07,
        f11,
        _bottom_right_corner(f11, f08, padding),
        f08,
        f05,
        padding,
    )
    p05 = _pad_equator(
        f05,
        f01,
        _top_left_corner(f01, f00, padding),
        f00,
        f04,
        f08,
        _bottom_right_corner(f08, f09, padding),
        f09,
        f06,
        padding,
    )
    p06 = _pad_equator(
        f06,
        f02,
        _top_left_corner(f02, f01, padding),
        f01,
        f05,
        f09,
        _bottom_right_corner(f09, f10, padding),
        f10,
        f07,
        padding,
    )
    p07 = _pad_equator(
        f07,
        f03,
        _top_left_corner(f03, f02, padding),
        f02,
        f06,
        f10,
        _bottom_right_corner(f10, f11, padding),
        f11,
        f04,
        padding,
    )

    p08 = _pad_south(f08, f05, f00, f04, f11, f11, f10, f09, f09, padding)
    p09 = _pad_south(f09, f06, f01, f05, f08, f08, f11, f10, f10, padding)
    p10 = _pad_south(f10, f07, f02, f06, f09, f09, f08, f11, f11, padding)
    p11 = _pad_south(f11, f04, f03, f07, f10, f10, f09, f08, f08, padding)

    padded = torch.stack(
        (p00, p01, p02, p03, p04, p05, p06, p07, p08, p09, p10, p11),
        dim=1,
    )
    return _fold_faces(padded)


# ==========================================
# Core HEALPixPaddingConv2d operator (explicit tensors)
# ==========================================

def healpix_padding_conv2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    padding: int,
    stride: int,
    dilation: int,
    groups: int,
) -> torch.Tensor:
    """HEALPixPadding followed by Conv2d with zero internal padding."""
    x = healpix_padding(x, padding=padding)
    return F.conv2d(
        x,
        weight,
        bias=bias,
        stride=stride,
        padding=0,
        dilation=dilation,
        groups=groups,
    )


# ==========================================
# Model wrapper for end-to-end testing
# ==========================================

class Model(nn.Module):
    def __init__(
        self,
        in_channels: int = 544,
        out_channels: int = 544,
        kernel_size: int = 3,
        padding: int = 1,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.padding = padding
        self.stride = stride
        self.dilation = dilation
        self.groups = groups

        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels // groups, kernel_size, kernel_size)
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return healpix_padding_conv2d(
            x=x,
            weight=self.weight,
            bias=self.bias,
            padding=self.padding,
            stride=self.stride,
            dilation=self.dilation,
            groups=self.groups,
        )


# ==========================================
# Hyperparameters & Data Generation
# ==========================================

B = 1
FACES = 12
IN_CHANNELS = 544       # DLESyM trace: ConvNeXt hidden channels at nside=64
OUT_CHANNELS = 544      # DLESyM trace: [544, 544, 3, 3] 3x3 conv
H = 64
W = 64
KERNEL_SIZE = 3
PADDING = 1
STRIDE = 1
DILATION = 1
GROUPS = 1
BIAS = True



PROFILES = {
    "default-small": {'IN_CHANNELS': 32, 'OUT_CHANNELS': 32, 'H': 16, 'W': 16},
    "source-shape": {'IN_CHANNELS': IN_CHANNELS, 'OUT_CHANNELS': OUT_CHANNELS, 'H': H, 'W': W},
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
    IN_CHANNELS = profile['IN_CHANNELS']
    H = profile['H']
    W = profile['W']
    torch.manual_seed(42)
    x = torch.randn(B * FACES, IN_CHANNELS, H, W)
    return [x]


def get_init_inputs(profile_name=None):
    profile = get_profile(profile_name)
    IN_CHANNELS = profile['IN_CHANNELS']
    OUT_CHANNELS = profile['OUT_CHANNELS']
    return [
        IN_CHANNELS,
        OUT_CHANNELS,
        KERNEL_SIZE,
        PADDING,
        STRIDE,
        DILATION,
        GROUPS,
        BIAS,
    ]
