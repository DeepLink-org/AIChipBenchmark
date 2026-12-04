# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""AFNO3DLayer

Source: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/physicsnemo/models/dpot/dpot3d.py#L51
DPOT 3D block-diagonal frequency mixing. Includes the original retained modes, real/imaginary GELU, inverse FFT and residual. Allocations follow the input dtype.
"""

from __future__ import annotations

from torch import Tensor
from torch import nn

import torch
from torch import nn

PROFILES = {'grid-12x12x8': {'grid': (12, 12, 8), 'width': 16, 'modes': 4}, 'grid-24x24x12': {'grid': (24, 24, 12), 'width': 32, 'modes': 6}}
DEFAULT_PROFILE = 'grid-12x12x8'


def get_profile(profile_name=None):
    profile_name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[profile_name])
    except KeyError as exc:
        raise ValueError(f"unknown profile {profile_name!r}; choose from {tuple(PROFILES)}") from exc


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    return [torch.randn(1, profile["width"], *profile["grid"], generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        self.operation = AFNO3DLayer(width=self.profile["width"], num_blocks=4,
                                               modes=self.profile["modes"], temporal_modes=self.profile["modes"],
                                               channel_first=True)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        return self.operation(*inputs)

_ACTIVATIONS = {
    "gelu": nn.GELU(),
    "tanh": nn.Tanh(),
    "sigmoid": nn.Sigmoid(),
    "relu": nn.ReLU(),
    "leaky_relu": nn.LeakyReLU(0.1),
    "softplus": nn.Softplus(),
    "elu": nn.ELU(),
    "silu": nn.SiLU(),
}


def get_activation(name: str) -> nn.Module:
    """Get activation function by name."""
    key = name.lower()
    if key not in _ACTIVATIONS:
        raise ValueError(
            f"Unsupported activation '{name}'. Available: {list(_ACTIVATIONS)}"
        )
    return _ACTIVATIONS[key]


class AFNO3DLayer(nn.Module):
    r"""Adaptive Fourier Neural Operator 3D spectral mixing layer.

    Applies block-diagonal linear transforms in the 3D Fourier domain.

    Parameters
    ----------
    width : int
        Channel dimension (divisible by ``num_blocks``).
    num_blocks : int
        Number of block partitions for per-frequency weight matrices.
    modes : int
        Number of spatial (x & y) low-frequency modes to keep.
    temporal_modes : int
        Number of low-frequency modes to keep along z (temporal/depth) dimension in rFFT domain.
    hidden_size_factor : int
        Expansion factor for intermediate spectral channels.
    activation : str
        Activation function name.
    channel_first : bool
        If True expects (B,C,X,Y,Z), else (B,X,Y,Z,C).
    sparsity_threshold : float
        Lambda for optional soft-shrink (kept for experimentation, disabled by default).

    Forward
    -------
    x : torch.Tensor
        Input tensor of shape :math:`(B, C, X, Y, Z)` if ``channel_first`` else
        :math:`(B, X, Y, Z, C)`.

    Returns
    -------
    torch.Tensor
        Mixed tensor with the same layout and shape as the input.
    """

    def __init__(
        self,
        width: int = 32,
        num_blocks: int = 8,
        modes: int = 32,
        temporal_modes: int = 8,
        hidden_size_factor: int = 1,
        activation: str = "gelu",
        channel_first: bool = True,
        sparsity_threshold: float = 0.01,
    ) -> None:
        super().__init__()
        if width % num_blocks != 0:
            raise ValueError("width must be divisible by num_blocks")
        self.width = width
        self.num_blocks = num_blocks
        self.block_size = width // num_blocks
        self.modes = modes
        self.temporal_modes = temporal_modes
        self.hidden_size_factor = hidden_size_factor
        self.channel_first = channel_first
        self.sparsity_threshold = sparsity_threshold
        self.act = get_activation(activation)

        scale = 1.0 / (self.block_size * self.block_size * hidden_size_factor)
        self.w1 = nn.Parameter(
            scale
            * torch.rand(
                2, num_blocks, self.block_size, self.block_size * hidden_size_factor
            )
        )
        self.b1 = nn.Parameter(
            scale * torch.rand(2, num_blocks, self.block_size * hidden_size_factor)
        )
        self.w2 = nn.Parameter(
            scale
            * torch.rand(
                2, num_blocks, self.block_size * hidden_size_factor, self.block_size
            )
        )
        self.b2 = nn.Parameter(scale * torch.rand(2, num_blocks, self.block_size))

    def forward(self, x: Tensor) -> Tensor:  # noqa: D401
        if self.channel_first:
            b, c, hx, hy, hz = x.shape
            x = x.permute(0, 2, 3, 4, 1)  # (B,X,Y,Z,C)
        else:
            b, hx, hy, hz, c = x.shape
        residual = x

        # rFFT over spatial+depth dims (X,Y,Z). Output: (B,X,Y,Z//2+1,C)
        x_ft = torch.fft.rfftn(x, dim=(1, 2, 3), norm="ortho")
        x_ft = x_ft.view(b, hx, hy, x_ft.shape[3], self.num_blocks, self.block_size)

        kx = min(self.modes, hx)
        ky = min(self.modes, hy)
        kz = min(self.temporal_modes, x_ft.shape[3])

        o1_real = torch.zeros(
            b,
            hx,
            hy,
            x_ft.shape[3],
            self.num_blocks,
            self.block_size * self.hidden_size_factor,
            device=x.device, dtype=x.dtype,
        )
        o1_imag = torch.zeros_like(o1_real)
        o2_real = torch.zeros(
            b, hx, hy, x_ft.shape[3], self.num_blocks, self.block_size, device=x.device, dtype=x.dtype
        )
        o2_imag = torch.zeros_like(o2_real)

        # First complex linear + activation
        sel = (slice(None), slice(0, kx), slice(0, ky), slice(0, kz))
        o1_real[sel] = self.act(
            torch.einsum("...bi,bio->...bo", x_ft[sel].real, self.w1[0])
            - torch.einsum("...bi,bio->...bo", x_ft[sel].imag, self.w1[1])
            + self.b1[0]
        )
        o1_imag[sel] = self.act(
            torch.einsum("...bi,bio->...bo", x_ft[sel].imag, self.w1[0])
            + torch.einsum("...bi,bio->...bo", x_ft[sel].real, self.w1[1])
            + self.b1[1]
        )

        # Second complex linear
        o2_real[sel] = (
            torch.einsum("...bi,bio->...bo", o1_real[sel], self.w2[0])
            - torch.einsum("...bi,bio->...bo", o1_imag[sel], self.w2[1])
            + self.b2[0]
        )
        o2_imag[sel] = (
            torch.einsum("...bi,bio->...bo", o1_imag[sel], self.w2[0])
            + torch.einsum("...bi,bio->...bo", o1_real[sel], self.w2[1])
            + self.b2[1]
        )

        x_mix = torch.view_as_complex(torch.stack([o2_real, o2_imag], dim=-1))
        x_mix = x_mix.view(b, hx, hy, x_mix.shape[3], c)
        x_out = torch.fft.irfftn(x_mix, s=(hx, hy, hz), dim=(1, 2, 3), norm="ortho")
        x_out = x_out + residual
        if self.channel_first:
            x_out = x_out.permute(0, 4, 1, 2, 3)
        return x_out
