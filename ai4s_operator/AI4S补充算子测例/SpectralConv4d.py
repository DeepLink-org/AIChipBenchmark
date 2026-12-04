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

"""SpectralConv4d

Source: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/physicsnemo/nn/module/spectral_layers.py#L349
Original 4D spectral convolution, retaining each of the upstream low-frequency corners, contractions and inverse transform.
"""

from __future__ import annotations

from torch import Tensor
import torch.nn.functional as F

import torch
from torch import nn

PROFILES = {'small-grid': {'grid': (8, 8, 8, 8), 'channels': 4, 'modes': 3}, 'expanded-grid': {'grid': (12, 12, 12, 12), 'channels': 8, 'modes': 4}}
DEFAULT_PROFILE = 'small-grid'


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
    return [torch.randn(1, profile["channels"], *profile["grid"], generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        channels = self.profile["channels"]
        modes = (self.profile["modes"],) * 4
        self.operation = SpectralConv4d(channels, channels, *modes)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        return self.operation(*inputs)

class SpectralConv4d(nn.Module):
    """4D Fourier layer. It does FFT, linear transform, and Inverse FFT.

    Parameters
    ----------
    in_channels : int
        Number of input channels
    out_channels : int
        Number of output channels
    modes1 : int
        Number of Fourier modes to multiply in first dimension, at most floor(N/2) + 1
    modes2 : int
        Number of Fourier modes to multiply in second dimension, at most floor(N/2) + 1
    modes3 : int
        Number of Fourier modes to multiply in third dimension, at most floor(N/2) + 1
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes1: int,
        modes2: int,
        modes3: int,
        modes4: int,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels

        # Number of Fourier modes to multiply, at most floor(N/2) + 1
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        self.modes4 = modes4

        self.scale = 1 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            torch.empty(
                in_channels,
                out_channels,
                self.modes1,
                self.modes2,
                self.modes3,
                self.modes4,
                2,
            )
        )
        self.weights2 = nn.Parameter(
            torch.empty(
                in_channels,
                out_channels,
                self.modes1,
                self.modes2,
                self.modes3,
                self.modes4,
                2,
            )
        )
        self.weights3 = nn.Parameter(
            torch.empty(
                in_channels,
                out_channels,
                self.modes1,
                self.modes2,
                self.modes3,
                self.modes4,
                2,
            )
        )
        self.weights4 = nn.Parameter(
            torch.empty(
                in_channels,
                out_channels,
                self.modes1,
                self.modes2,
                self.modes3,
                self.modes4,
                2,
            )
        )
        self.weights5 = nn.Parameter(
            torch.empty(
                in_channels,
                out_channels,
                self.modes1,
                self.modes2,
                self.modes3,
                self.modes4,
                2,
            )
        )
        self.weights6 = nn.Parameter(
            torch.empty(
                in_channels,
                out_channels,
                self.modes1,
                self.modes2,
                self.modes3,
                self.modes4,
                2,
            )
        )
        self.weights7 = nn.Parameter(
            torch.empty(
                in_channels,
                out_channels,
                self.modes1,
                self.modes2,
                self.modes3,
                self.modes4,
                2,
            )
        )
        self.weights8 = nn.Parameter(
            torch.empty(
                in_channels,
                out_channels,
                self.modes1,
                self.modes2,
                self.modes3,
                self.modes4,
                2,
            )
        )
        self.reset_parameters()

    def compl_mul4d(
        self,
        input: Complex[Tensor, "batch in_channels modes1 modes2 modes3 modes4"],
        weights: Float[
            Tensor, "in_channels out_channels modes1 modes2 modes3 modes4 2"
        ],
    ) -> Complex[Tensor, "batch out_channels modes1 modes2 modes3 modes4"]:
        """Complex multiplication

        Parameters
        ----------
        input : Tensor
            Input tensor
        weights : Tensor
            Weights tensor

        Returns
        -------
        Tensor
            Product of complex multiplication
        """
        # (batch, in_channels, modes1, modes2, modes3, modes4),
        #   (in_channels, out_channels, modes1, modes2, modes3, modes4)
        #   -> (batch, out_channels, modes1, modes2, modes3, modes4)
        cweights = torch.view_as_complex(weights)
        return torch.einsum("bixyzt,ioxyzt->boxyzt", input, cweights)

    def forward(
        self, x: Float[Tensor, "batch in_channels d1 d2 d3 d4"]
    ) -> Float[Tensor, "batch out_channels d1 d2 d3 d4"]:
        x_ft = torch.fft.rfftn(
            x, dim=[-4, -3, -2, -1]
        )  # (batch, in_channels, d1, d2, d3, d4//2+1) complex
        d1, d2, d3, d4 = (
            x_ft.size(-4),
            x_ft.size(-3),
            x_ft.size(-2),
            x_ft.size(-1),
        )  # d4 = d4//2+1

        # Initialize output in frequency space
        out_ft = torch.zeros(
            x.size(0),
            self.out_channels,
            d1,
            d2,
            d3,
            d4,
            dtype=torch.cfloat,
            device=x.device,
        )  # (batch, out_channels, d1, d2, d3, d4) complex

        # Accumulate Fourier modes. Use .contiguous() on sliced complex tensors and
        # padding (not slice assignment) for torch.compile compatibility.
        # Slice assignment causes gradient stride issues in the Inductor backward pass.
        # Pad format for 4D: (d4_left, d4_right, d3_front, d3_back, d2_top, d2_bottom, d1_near, d1_far)
        pad_d4 = d4 - self.modes4
        pad_d3 = d3 - self.modes3
        pad_d2 = d2 - self.modes2
        pad_d1 = d1 - self.modes1
        # [:modes1, :modes2, :modes3, :modes4]
        out_ft = out_ft + F.pad(
            self.compl_mul4d(
                x_ft[
                    :, :, : self.modes1, : self.modes2, : self.modes3, : self.modes4
                ].contiguous(),
                self.weights1,
            ),
            (0, pad_d4, 0, pad_d3, 0, pad_d2, 0, pad_d1),
        )
        # [-modes1:, :modes2, :modes3, :modes4]
        out_ft = out_ft + F.pad(
            self.compl_mul4d(
                x_ft[
                    :, :, -self.modes1 :, : self.modes2, : self.modes3, : self.modes4
                ].contiguous(),
                self.weights2,
            ),
            (0, pad_d4, 0, pad_d3, 0, pad_d2, pad_d1, 0),
        )
        # [:modes1, -modes2:, :modes3, :modes4]
        out_ft = out_ft + F.pad(
            self.compl_mul4d(
                x_ft[
                    :, :, : self.modes1, -self.modes2 :, : self.modes3, : self.modes4
                ].contiguous(),
                self.weights3,
            ),
            (0, pad_d4, 0, pad_d3, pad_d2, 0, 0, pad_d1),
        )
        # [:modes1, :modes2, -modes3:, :modes4]
        out_ft = out_ft + F.pad(
            self.compl_mul4d(
                x_ft[
                    :, :, : self.modes1, : self.modes2, -self.modes3 :, : self.modes4
                ].contiguous(),
                self.weights4,
            ),
            (0, pad_d4, pad_d3, 0, 0, pad_d2, 0, pad_d1),
        )
        # [-modes1:, -modes2:, :modes3, :modes4]
        out_ft = out_ft + F.pad(
            self.compl_mul4d(
                x_ft[
                    :, :, -self.modes1 :, -self.modes2 :, : self.modes3, : self.modes4
                ].contiguous(),
                self.weights5,
            ),
            (0, pad_d4, 0, pad_d3, pad_d2, 0, pad_d1, 0),
        )
        # [-modes1:, :modes2, -modes3:, :modes4]
        out_ft = out_ft + F.pad(
            self.compl_mul4d(
                x_ft[
                    :, :, -self.modes1 :, : self.modes2, -self.modes3 :, : self.modes4
                ].contiguous(),
                self.weights6,
            ),
            (0, pad_d4, pad_d3, 0, 0, pad_d2, pad_d1, 0),
        )
        # [:modes1, -modes2:, -modes3:, :modes4]
        out_ft = out_ft + F.pad(
            self.compl_mul4d(
                x_ft[
                    :, :, : self.modes1, -self.modes2 :, -self.modes3 :, : self.modes4
                ].contiguous(),
                self.weights7,
            ),
            (0, pad_d4, pad_d3, 0, pad_d2, 0, 0, pad_d1),
        )
        # [-modes1:, -modes2:, -modes3:, :modes4]
        out_ft = out_ft + F.pad(
            self.compl_mul4d(
                x_ft[
                    :, :, -self.modes1 :, -self.modes2 :, -self.modes3 :, : self.modes4
                ].contiguous(),
                self.weights8,
            ),
            (0, pad_d4, pad_d3, 0, pad_d2, 0, pad_d1, 0),
        )

        # Return to physical space
        return torch.fft.irfftn(
            out_ft, s=(x.size(-4), x.size(-3), x.size(-2), x.size(-1))
        )  # (batch, out_channels, d1, d2, d3, d4) real

    def reset_parameters(self):
        """Reset spectral weights with distribution scale*U(0,1)"""
        self.weights1.data = self.scale * torch.rand(self.weights1.data.shape)
        self.weights2.data = self.scale * torch.rand(self.weights2.data.shape)
        self.weights3.data = self.scale * torch.rand(self.weights3.data.shape)
        self.weights4.data = self.scale * torch.rand(self.weights4.data.shape)
        self.weights5.data = self.scale * torch.rand(self.weights5.data.shape)
        self.weights6.data = self.scale * torch.rand(self.weights6.data.shape)
        self.weights7.data = self.scale * torch.rand(self.weights7.data.shape)
        self.weights8.data = self.scale * torch.rand(self.weights8.data.shape)
