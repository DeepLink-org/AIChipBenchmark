# ignore_header_test
# ruff: noqa: E402

"""SubPixel_ConvolutionalBlock3d

Source: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/physicsnemo/models/srrn/super_res_net.py#L362
Original SRResNet 3-D convolution, voxel shuffle and PReLU chain.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'grid-12': {'side': 12}, 'grid-28': {'side': 28}}
DEFAULT_PROFILE = 'grid-12'


def get_profile(profile_name=None):
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[name])
    except KeyError:
        raise ValueError(f"unknown profile {name!r}; choose from {tuple(PROFILES)}") from None


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    n = profile["side"]
    return [torch.randn(2, 6, n, n, n, generator=generator)]


class PixelShuffle3d(nn.Module):
    r"""3D pixel-shuffle operation for sub-pixel upscaling.

    Rearranges elements in a tensor of shape :math:`(B, C \times r^3, D, H, W)`
    to a tensor of shape :math:`(B, C, D \times r, H \times r, W \times r)`
    where :math:`r` is the upscale factor.

    Parameters
    ----------
    scale : int
        Upscale factor. Channel dimension is reduced by ``scale^3``.

    Forward
    -------
    input : torch.Tensor
        Input tensor of shape :math:`(B, C \times r^3, D, H, W)`.

    Outputs
    -------
    torch.Tensor
        Output tensor of shape :math:`(B, C, D \times r, H \times r, W \times r)`.

    Notes
    -----
    Reference: http://www.multisilicon.com/blog/a25332339.html
    """

    def __init__(self, scale: int):
        super().__init__()
        self.scale = scale

    def forward(
        self, input: Float[Tensor, "batch channels_in depth height width"]
    ) -> Float[Tensor, "batch channels_out depth_out height_out width_out"]:
        r"""Forward pass of pixel shuffle."""
        batch_size, channels, in_depth, in_height, in_width = input.size()
        nOut = int(channels // self.scale**3)

        out_depth = in_depth * self.scale
        out_height = in_height * self.scale
        out_width = in_width * self.scale

        input_view = input.contiguous().view(
            batch_size,
            nOut,
            self.scale,
            self.scale,
            self.scale,
            in_depth,
            in_height,
            in_width,
        )

        output = input_view.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()

        return output.view(batch_size, nOut, out_depth, out_height, out_width)


class SubPixel_ConvolutionalBlock3d(nn.Module):
    r"""Convolutional block with pixel shuffle for sub-pixel upscaling.

    Parameters
    ----------
    kernel_size : int, optional, default=3
        Convolutional kernel size.
    conv_layer_size : int, optional, default=64
        Latent channel size.
    scaling_factor : int, optional, default=2
        Pixel shuffle scaling factor.

    Forward
    -------
    input : torch.Tensor
        Input tensor of shape :math:`(B, C, D, H, W)`.

    Outputs
    -------
    torch.Tensor
        Output tensor of shape :math:`(B, C, D \times s, H \times s, W \times s)`
        where :math:`s` is the ``scaling_factor``.
    """

    def __init__(
        self, kernel_size: int = 3, conv_layer_size: int = 64, scaling_factor: int = 2
    ):
        super().__init__()

        # A convolutional layer that increases the number of channels
        # by scaling factor^3, followed by pixel shuffle and PReLU
        self.conv = nn.Conv3d(
            in_channels=conv_layer_size,
            out_channels=conv_layer_size * (scaling_factor**3),
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        # These additional channels are shuffled to form additional pixels,
        #  upscaling each dimension by the scaling factor
        self.pixel_shuffle = PixelShuffle3d(scaling_factor)
        self.prelu = nn.PReLU()

    def forward(
        self, input: Float[Tensor, "batch channels depth height width"]
    ) -> Float[Tensor, "batch channels depth_out height_out width_out"]:
        r"""Forward pass of sub-pixel convolutional block."""
        output = self.conv(input)  # (B, C * s^3, D, H, W)
        output = self.pixel_shuffle(output)  # (B, C, D*s, H*s, W*s)
        output = self.prelu(output)  # (B, C, D*s, H*s, W*s)

        return output


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        self.operation = SubPixel_ConvolutionalBlock3d(conv_layer_size=6)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        return self.operation(*inputs)
