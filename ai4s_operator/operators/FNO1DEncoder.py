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

"""FNO1DEncoder

Source: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/physicsnemo/nn/module/fno_layers.py#L35
Original PhysicsNeMo lift, coordinate augmentation, padding, spectral convolution and residual pointwise layers.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torch import Tensor

PROFILES = {'grid-32': {'shape': (32,), 'modes': 2}, 'grid-256': {'shape': (256,), 'modes': 3}}
DEFAULT_PROFILE = 'grid-32'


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
    return [torch.randn(1, 4, *profile["shape"], generator=generator)]


class ConvFCLayer(nn.Module):
    r"""Base class for 1x1 convolutional layers acting on image channels.

    This abstract base class provides activation handling for convolutional
    layers that act like fully connected layers over the channel dimension.

    Parameters
    ----------
    activation_fn : Union[nn.Module, Callable[[Tensor], Tensor], None], optional, default=None
        Activation function to use. Can be ``None`` for no activation.
    activation_par : Union[nn.Parameter, None], optional, default=None
        Learnable scaling parameter for adaptive activations.

    Forward
    -------
    x : torch.Tensor
        Input tensor (shape depends on subclass).

    Outputs
    -------
    torch.Tensor
        Output tensor with activation applied.
    """

    def __init__(
        self,
        activation_fn: Union[nn.Module, Callable[[Tensor], Tensor], None] = None,
        activation_par: Union[nn.Parameter, None] = None,
    ) -> None:
        super().__init__()
        if activation_fn is None:
            self.activation_fn = nn.Identity()
        else:
            self.activation_fn = activation_fn
        self.activation_par = activation_par

    def apply_activation(self, x: Tensor) -> Tensor:
        r"""Apply activation function with optional learnable scaling.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of arbitrary shape.

        Returns
        -------
        torch.Tensor
            Tensor with activation applied, same shape as input.
        """
        if self.activation_par is None:
            x = self.activation_fn(x)
        else:
            x = self.activation_fn(self.activation_par * x)
        return x


class Conv1dFCLayer(ConvFCLayer):
    r"""Channel-wise fully connected layer using 1D convolutions.

    Applies a 1x1 convolution followed by an optional activation function.
    This is equivalent to a fully connected layer operating on the channel
    dimension of 1D signals.

    Parameters
    ----------
    in_features : int
        Number of input channels :math:`C_{in}`.
    out_features : int
        Number of output channels :math:`C_{out}`.
    activation_fn : Union[nn.Module, Callable[[Tensor], Tensor], None], optional, default=None
        Activation function to use. Can be ``None`` for no activation.
    activation_par : Union[nn.Parameter, None], optional, default=None
        Learnable scaling parameter for adaptive activations.
    weight_norm : bool, optional, default=False
        Weight normalization (not currently supported, raises ``NotImplementedError``).

    Forward
    -------
    x : torch.Tensor
        Input tensor of shape :math:`(B, C_{in}, L)` where :math:`B` is batch size
        and :math:`L` is sequence length.

    Outputs
    -------
    torch.Tensor
        Output tensor of shape :math:`(B, C_{out}, L)`.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        activation_fn: Union[nn.Module, Callable[[Tensor], Tensor], None] = None,
        activation_par: Union[nn.Parameter, None] = None,
        weight_norm: bool = False,
    ) -> None:
        super().__init__(activation_fn, activation_par)
        self.in_channels = in_features
        self.out_channels = out_features
        self.conv = nn.Conv1d(in_features, out_features, kernel_size=1, bias=True)
        self.reset_parameters()

        if weight_norm:
            raise NotImplementedError("Weight norm not supported for Conv FC layers")

    def reset_parameters(self) -> None:
        """Reset layer weights to Xavier uniform initialization."""
        nn.init.constant_(self.conv.bias, 0)
        nn.init.xavier_uniform_(self.conv.weight)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through the 1D convolutional layer."""
        x = self.conv(x)
        x = self.apply_activation(x)
        return x

class SpectralConv1d(nn.Module):
    """1D Fourier layer. It does FFT, linear transform, and Inverse FFT.

    Parameters
    ----------
    in_channels : int
        Number of input channels
    out_channels : int
        Number of output channels
    modes1 : int
        Number of Fourier modes to multiply, at most floor(N/2) + 1
    """

    def __init__(self, in_channels: int, out_channels: int, modes1: int):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = (
            modes1  # Number of Fourier modes to multiply, at most floor(N/2) + 1
        )

        self.scale = 1 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            torch.empty(in_channels, out_channels, self.modes1, 2)
        )
        self.reset_parameters()

    def compl_mul1d(
        self,
        input: Complex[Tensor, "batch in_channels modes"],
        weights: Float[Tensor, "in_channels out_channels modes 2"],
    ) -> Complex[Tensor, "batch out_channels modes"]:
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
        # (batch, in_channels, modes), (in_channels, out_channels, modes) -> (batch, out_channels, modes)
        cweights = torch.view_as_complex(weights)
        return torch.einsum("bix,iox->box", input, cweights)

    def forward(
        self, x: Float[Tensor, "batch in_channels x"]
    ) -> Float[Tensor, "batch out_channels x"]:
        bsize = x.shape[0]
        x_ft = torch.fft.rfft(x)  # (batch, in_channels, x//2+1) complex

        # Multiply relevant Fourier modes
        out_ft = torch.zeros(
            bsize,
            self.out_channels,
            x.size(-1) // 2 + 1,
            device=x.device,
            dtype=torch.cfloat,
        )  # (batch, out_channels, x//2+1) complex
        out_ft[:, :, : self.modes1] = self.compl_mul1d(
            x_ft[:, :, : self.modes1],
            self.weights1,
        )

        # Return to physical space
        x = torch.fft.irfft(out_ft, n=x.size(-1))  # (batch, out_channels, x) real
        return x

    def reset_parameters(self):
        """Reset spectral weights with distribution scale*U(0,1)"""
        self.weights1.data = self.scale * torch.rand(self.weights1.data.shape)

class FNO1DEncoder(nn.Module):
    r"""1D Spectral encoder for FNO.

    This encoder applies a lifting network followed by spectral convolution layers
    in the Fourier domain for 1D input data.

    Parameters
    ----------
    in_channels : int, optional, default=1
        Number of input channels.
    num_fno_layers : int, optional, default=4
        Number of spectral convolutional 
    fno_layer_size : int, optional, default=32
        Latent features size in spectral convolutions.
    num_fno_modes : Union[int, List[int]], optional, default=16
        Number of Fourier modes kept in spectral convolutions.
    padding : Union[int, List[int]], optional, default=8
        Domain padding for spectral convolutions.
    padding_type : str, optional, default="constant"
        Type of padding for spectral convolutions.
    activation_fn : nn.Module, optional, default=nn.GELU()
        Activation function.
    coord_features : bool, optional, default=True
        Use coordinate grid as additional feature map.

    Forward
    -------
    x : torch.Tensor
        Input tensor of shape :math:`(B, C_{in}, L)` where :math:`B` is batch size,
        :math:`C_{in}` is the number of input channels, and :math:`L` is the
        sequence length (spatial dimension).

    Outputs
    -------
    torch.Tensor
        Output tensor of shape :math:`(B, C_{latent}, L)` where :math:`C_{latent}`
        is ``fno_layer_size``.

    Examples
    --------
    >>> import torch
    >>> encoder = FNO1DEncoder(in_channels=3, fno_layer_size=32, num_fno_modes=8)
    >>> x = torch.randn(4, 3, 64)
    >>> output = encoder(x)
    >>> output.shape
    torch.Size([4, 32, 64])
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_fno_layers: int = 4,
        fno_layer_size: int = 32,
        num_fno_modes: Union[int, List[int]] = 16,
        padding: Union[int, List[int]] = 8,
        padding_type: str = "constant",
        activation_fn: nn.Module = nn.GELU(),
        coord_features: bool = True,
    ) -> None:
        super().__init__()

        self._input_channels = in_channels
        self.in_channels = in_channels
        self.num_fno_layers = num_fno_layers
        self.fno_width = fno_layer_size
        self.activation_fn = activation_fn

        # Add relative coordinate feature
        self.coord_features = coord_features
        if self.coord_features:
            self.in_channels = self.in_channels + 1

        # Padding values for spectral conv
        if isinstance(padding, int):
            padding = [padding]
        self.pad = padding[:1]
        self.ipad = [-pad if pad > 0 else None for pad in self.pad]
        self.padding_type = padding_type

        if isinstance(num_fno_modes, int):
            num_fno_modes = [num_fno_modes]

        # build lift
        self._build_lift_network()
        self._build_fno(num_fno_modes)

    def _build_lift_network(self) -> None:
        r"""Construct network for lifting variables to latent space."""
        self.lift_network = torch.nn.Sequential()
        self.lift_network.append(
            Conv1dFCLayer(self.in_channels, int(self.fno_width / 2))
        )
        self.lift_network.append(self.activation_fn)
        self.lift_network.append(
            Conv1dFCLayer(int(self.fno_width / 2), self.fno_width)
        )

    def _build_fno(self, num_fno_modes: List[int]) -> None:
        r"""Construct FNO spectral convolution 

        Parameters
        ----------
        num_fno_modes : List[int]
            Number of Fourier modes kept in spectral convolutions.
        """
        # Build Neural Fourier Operators
        self.spconv_layers = nn.ModuleList()
        self.conv_layers = nn.ModuleList()
        for _ in range(self.num_fno_layers):
            self.spconv_layers.append(
                SpectralConv1d(self.fno_width, self.fno_width, num_fno_modes[0])
            )
            self.conv_layers.append(nn.Conv1d(self.fno_width, self.fno_width, 1))

    def forward(self, x: Float[Tensor, "B C_in L"]) -> Float[Tensor, "B C_latent L"]:
        r"""Forward pass of the 1D FNO encoder."""
        # Input validation: single check for ndim and channels
        if not torch.compiler.is_compiling():
            if x.ndim != 3 or x.shape[1] != self._input_channels:
                raise ValueError(
                    f"Expected 3D input (B, {self._input_channels}, L), "
                    f"got {x.ndim}D tensor with shape {tuple(x.shape)}"
                )

        # Add coordinate features if enabled
        if self.coord_features:
            coord_feat = self._meshgrid(list(x.shape), x.device)
            x = torch.cat((x, coord_feat), dim=1)

        # Lift input to latent space
        x = self.lift_network(x)

        # Apply padding for spectral convolution
        x = F.pad(x, (0, self.pad[0]), mode=self.padding_type)

        # Apply spectral convolution layers
        for k, conv_w in enumerate(zip(self.conv_layers, self.spconv_layers)):
            conv, w = conv_w
            if k < len(self.conv_layers) - 1:
                x = self.activation_fn(conv(x) + w(x))
            else:
                x = conv(x) + w(x)

        # Remove padding
        x = x[..., : self.ipad[0]]
        return x

    def _meshgrid(self, shape: List[int], device: torch.device) -> Tensor:
        r"""Create 1D meshgrid feature.

        Parameters
        ----------
        shape : List[int]
            Tensor shape as ``[batch, channels, L]``.
        device : torch.device
            Device model is on.

        Returns
        -------
        Tensor
            Meshgrid tensor of shape :math:`(B, 1, L)`.
        """
        bsize, size_x = shape[0], shape[2]
        grid_x = torch.linspace(0, 1, size_x, dtype=torch.float32, device=device)
        grid_x = grid_x.unsqueeze(0).unsqueeze(0).repeat(bsize, 1, 1)
        return grid_x

    def grid_to_points(self, value: Tensor) -> Tuple[Tensor, List[int]]:
        r"""Convert from grid-based (image) to point-based representation.

        Parameters
        ----------
        value : Tensor
            Grid tensor of shape :math:`(B, C, L)`.

        Returns
        -------
        Tuple[Tensor, List[int]]
            Tuple of (flattened tensor, original shape).
        """
        y_shape = list(value.size())
        output = torch.permute(value, (0, 2, 1))
        return output.reshape(-1, output.size(-1)), y_shape

    def points_to_grid(self, value: Tensor, shape: List[int]) -> Tensor:
        r"""Convert from point-based to grid-based (image) representation.

        Parameters
        ----------
        value : Tensor
            Point tensor of shape :math:`(B \times X, C)`.
        shape : List[int]
            Original grid shape as ``[B, C, L]``.

        Returns
        -------
        Tensor
            Grid tensor of shape :math:`(B, C, L)`.
        """
        output = value.reshape(shape[0], shape[2], value.size(-1))
        return torch.permute(output, (0, 2, 1))


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        self.operation = FNO1DEncoder(in_channels=4, num_fno_layers=2, fno_layer_size=8, num_fno_modes=self.profile["modes"], padding=2)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        return self.operation(*inputs)
