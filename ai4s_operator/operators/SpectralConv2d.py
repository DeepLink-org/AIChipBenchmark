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

"""SpectralConv2d

Source: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/physicsnemo/nn/module/spectral_layers.py#L106
Original 2D spectral convolution, retaining each of the upstream low-frequency corners, contractions and inverse transform.
"""

from __future__ import annotations

from torch import Tensor
import torch.nn.functional as F

import torch
from torch import nn

PROFILES = {'small-grid': {'grid': (16, 16), 'channels': 4, 'modes': 3}, 'expanded-grid': {'grid': (32, 32), 'channels': 8, 'modes': 4}}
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
        modes = (self.profile["modes"],) * 2
        self.operation = SpectralConv2d(channels, channels, *modes)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        return self.operation(*inputs)

class SpectralConv2d(nn.Module):
    """2D Fourier layer. It does FFT, linear transform, and Inverse FFT.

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
    """

    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = (
            modes1  # Number of Fourier modes to multiply, at most floor(N/2) + 1
        )
        self.modes2 = modes2

        self.scale = 1 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            torch.empty(in_channels, out_channels, self.modes1, self.modes2, 2)
        )
        self.weights2 = nn.Parameter(
            torch.empty(in_channels, out_channels, self.modes1, self.modes2, 2)
        )
        self.reset_parameters()

    def compl_mul2d(
        self,
        input: Complex[Tensor, "batch in_channels modes1 modes2"],
        weights: Float[Tensor, "in_channels out_channels modes1 modes2 2"],
    ) -> Complex[Tensor, "batch out_channels modes1 modes2"]:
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
        # (batch, in_channels, modes1, modes2), (in_channels, out_channels, modes1, modes2)
        #   -> (batch, out_channels, modes1, modes2)
        cweights = torch.view_as_complex(weights)
        return torch.einsum("bixy,ioxy->boxy", input, cweights)

    def forward(
        self, x: Float[Tensor, "batch in_channels h w"]
    ) -> Float[Tensor, "batch out_channels h w"]:
        x_ft = torch.fft.rfft2(x)  # (batch, in_channels, h, w//2+1) complex
        h, w = x_ft.size(-2), x_ft.size(-1)  # h=h, w=w//2+1

        # Initialize output in frequency space
        out_ft = torch.zeros(
            x.size(0), self.out_channels, h, w, dtype=torch.cfloat, device=x.device
        )  # (batch, out_channels, h, w) complex

        # Accumulate Fourier modes. Use .contiguous() on sliced complex tensors and
        # padding (not slice assignment) for torch.compile compatibility.
        # Slice assignment causes gradient stride issues in the Inductor backward pass.
        # Pad format: (left, right, top, bottom) for last 2 dims
        out_ft = out_ft + F.pad(
            self.compl_mul2d(
                x_ft[:, :, : self.modes1, : self.modes2].contiguous(), self.weights1
            ),
            (0, w - self.modes2, 0, h - self.modes1),
        )
        out_ft = out_ft + F.pad(
            self.compl_mul2d(
                x_ft[:, :, -self.modes1 :, : self.modes2].contiguous(), self.weights2
            ),
            (0, w - self.modes2, h - self.modes1, 0),
        )

        # Return to physical space
        return torch.fft.irfft2(
            out_ft, s=(x.size(-2), x.size(-1))
        )  # (batch, out_channels, h, w) real

    def reset_parameters(self):
        """Reset spectral weights with distribution scale*U(0,1)"""
        self.weights1.data = self.scale * torch.rand(self.weights1.data.shape)
        self.weights2.data = self.scale * torch.rand(self.weights2.data.shape)
