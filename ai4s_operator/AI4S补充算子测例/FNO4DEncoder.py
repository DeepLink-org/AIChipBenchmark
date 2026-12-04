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

"""FNO4DEncoder

Source: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/physicsnemo/nn/module/fno_layers.py#L672
Original PhysicsNeMo lift, coordinate augmentation, padding, spectral convolution and residual pointwise layers.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torch import Tensor

PROFILES = {'grid-8x8x10x12': {'shape': (8, 8, 10, 12), 'modes': 2}, 'grid-10x12x14x16': {'shape': (10, 12, 14, 16), 'modes': 3}}
DEFAULT_PROFILE = 'grid-8x8x10x12'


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


class ConvNdFCLayer(ConvFCLayer):
    r"""Channel-wise fully connected layer with N-dimensional convolutions.

    Applies a kernel-1 convolution followed by an optional activation function.
    For dimensions 1, 2, or 3, use :class:`Conv1dFCLayer`, :class:`Conv2dFCLayer`,
    or :class:`Conv3dFCLayer` instead for better performance.

    Parameters
    ----------
    in_channels : int
        Number of input channels :math:`C_{in}`.
    out_channels : int
        Number of output channels :math:`C_{out}`.
    activation_fn : Union[nn.Module, None], optional, default=None
        Activation function to use. Can be ``None`` for no activation.
    activation_par : Union[nn.Parameter, None], optional, default=None
        Learnable scaling parameter for adaptive activations.

    Forward
    -------
    x : torch.Tensor
        Input tensor of shape :math:`(B, C_{in}, *spatial)` where :math:`B` is
        batch size and :math:`*spatial` represents arbitrary spatial dimensions.

    Outputs
    -------
    torch.Tensor
        Output tensor of shape :math:`(B, C_{out}, *spatial)`.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        activation_fn: Union[nn.Module, None] = None,
        activation_par: Union[nn.Parameter, None] = None,
    ) -> None:
        super().__init__(activation_fn, activation_par)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv = ConvNdKernel1Layer(in_channels, out_channels)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Reset layer weights by recursively applying Xavier initialization."""
        self.conv.apply(self.initialise_parameters)

    def initialise_parameters(self, model: nn.Module) -> None:
        """Initialize weights and biases for a module.

        Parameters
        ----------
        model : nn.Module
            Module to initialize.
        """
        if hasattr(model, "bias"):
            nn.init.constant_(model.bias, 0)
        if hasattr(model, "weight"):
            nn.init.xavier_uniform_(model.weight)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through the N-dimensional convolutional layer."""
        x = self.conv(x)
        x = self.apply_activation(x)
        return x


class ConvNdKernel1Layer(nn.Module):
    r"""Kernel-1 convolution layer for N-dimensional inputs.

    Implements a 1x1 convolution by reshaping the input to 1D, applying
    a 1D convolution, and reshaping back. For dimensions 1, 2, or 3, use
    the specialized layer classes for better performance.

    Parameters
    ----------
    in_channels : int
        Number of input channels :math:`C_{in}`.
    out_channels : int
        Number of output channels :math:`C_{out}`.

    Forward
    -------
    x : torch.Tensor
        Input tensor of shape :math:`(B, C_{in}, *spatial)` where :math:`B` is
        batch size and :math:`*spatial` represents arbitrary spatial dimensions.

    Outputs
    -------
    torch.Tensor
        Output tensor of shape :math:`(B, C_{out}, *spatial)`.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through the N-dimensional kernel-1 convolution."""
        dims = list(x.size())
        dims[1] = self.out_channels
        x = self.conv(x.view(dims[0], self.in_channels, -1)).view(dims)
        return x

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

class FNO4DEncoder(nn.Module):
    r"""4D Spectral encoder for FNO.

    This encoder applies a lifting network followed by spectral convolution layers
    in the Fourier domain for 4D input data (3D spatial + time).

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
        Input tensor of shape :math:`(B, C_{in}, X, Y, Z, T)` where :math:`B` is batch
        size, :math:`C_{in}` is the number of input channels, and :math:`X, Y, Z, T`
        are spatial and temporal dimensions.

    Outputs
    -------
    torch.Tensor
        Output tensor of shape :math:`(B, C_{latent}, X, Y, Z, T)` where
        :math:`C_{latent}` is ``fno_layer_size``.

    Examples
    --------
    >>> import torch
    >>> encoder = FNO4DEncoder(in_channels=3, fno_layer_size=32, num_fno_modes=4)
    >>> x = torch.randn(2, 3, 8, 8, 8, 8)
    >>> output = encoder(x)
    >>> output.shape
    torch.Size([2, 32, 8, 8, 8, 8])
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
        self.coord_features = coord_features
        self.activation_fn = activation_fn

        # Add relative coordinate feature
        if self.coord_features:
            self.in_channels = self.in_channels + 4

        # Padding values for spectral conv
        if isinstance(padding, int):
            padding = [padding, padding, padding, padding]
        padding = padding + [0, 0, 0, 0]  # Pad with zeros for smaller lists
        self.pad = padding[:4]
        self.ipad = [-pad if pad > 0 else None for pad in self.pad]
        self.padding_type = padding_type

        if isinstance(num_fno_modes, int):
            num_fno_modes = [num_fno_modes, num_fno_modes, num_fno_modes, num_fno_modes]

        # build lift
        self._build_lift_network()
        self._build_fno(num_fno_modes)

    def _build_lift_network(self) -> None:
        r"""Construct network for lifting variables to latent space."""
        # Initial lift network
        self.lift_network = torch.nn.Sequential()
        self.lift_network.append(
            ConvNdFCLayer(self.in_channels, int(self.fno_width / 2))
        )
        self.lift_network.append(self.activation_fn)
        self.lift_network.append(
            ConvNdFCLayer(int(self.fno_width / 2), self.fno_width)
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
                SpectralConv4d(
                    self.fno_width,
                    self.fno_width,
                    num_fno_modes[0],
                    num_fno_modes[1],
                    num_fno_modes[2],
                    num_fno_modes[3],
                )
            )
            self.conv_layers.append(
                ConvNdKernel1Layer(self.fno_width, self.fno_width)
            )

    def forward(
        self, x: Float[Tensor, "B C_in X Y Z T"]
    ) -> Float[Tensor, "B C_latent X Y Z T"]:
        r"""Forward pass of the 4D FNO encoder."""
        # Input validation: single check for ndim and channels
        if not torch.compiler.is_compiling():
            if x.ndim != 6 or x.shape[1] != self._input_channels:
                raise ValueError(
                    f"Expected 6D input (B, {self._input_channels}, X, Y, Z, T), "
                    f"got {x.ndim}D tensor with shape {tuple(x.shape)}"
                )

        # Add coordinate features if enabled
        if self.coord_features:
            coord_feat = self._meshgrid(list(x.shape), x.device)
            x = torch.cat((x, coord_feat), dim=1)

        # Lift input to latent space
        x = self.lift_network(x)

        # Apply padding for spectral convolution
        x = F.pad(
            x,
            (0, self.pad[3], 0, self.pad[2], 0, self.pad[1], 0, self.pad[0]),
            mode=self.padding_type,
        )

        # Apply spectral convolution layers
        for k, conv_w in enumerate(zip(self.conv_layers, self.spconv_layers)):
            conv, w = conv_w
            if k < len(self.conv_layers) - 1:
                x = self.activation_fn(conv(x) + w(x))
            else:
                x = conv(x) + w(x)

        # Remove padding
        x = x[..., : self.ipad[0], : self.ipad[1], : self.ipad[2], : self.ipad[3]]
        return x

    def _meshgrid(self, shape: List[int], device: torch.device) -> Tensor:
        r"""Create 4D meshgrid feature.

        Parameters
        ----------
        shape : List[int]
            Tensor shape as ``[batch, channels, x, y, z, t]``.
        device : torch.device
            Device model is on.

        Returns
        -------
        Tensor
            Meshgrid tensor of shape :math:`(B, 4, X, Y, Z, T)`.
        """
        bsize, size_x, size_y, size_z, size_t = (
            shape[0],
            shape[2],
            shape[3],
            shape[4],
            shape[5],
        )
        grid_x = torch.linspace(0, 1, size_x, dtype=torch.float32, device=device)
        grid_y = torch.linspace(0, 1, size_y, dtype=torch.float32, device=device)
        grid_z = torch.linspace(0, 1, size_z, dtype=torch.float32, device=device)
        grid_t = torch.linspace(0, 1, size_t, dtype=torch.float32, device=device)
        grid_x, grid_y, grid_z, grid_t = torch.meshgrid(
            grid_x, grid_y, grid_z, grid_t, indexing="ij"
        )
        grid_x = grid_x.unsqueeze(0).unsqueeze(0).repeat(bsize, 1, 1, 1, 1, 1)
        grid_y = grid_y.unsqueeze(0).unsqueeze(0).repeat(bsize, 1, 1, 1, 1, 1)
        grid_z = grid_z.unsqueeze(0).unsqueeze(0).repeat(bsize, 1, 1, 1, 1, 1)
        grid_t = grid_t.unsqueeze(0).unsqueeze(0).repeat(bsize, 1, 1, 1, 1, 1)
        return torch.cat((grid_x, grid_y, grid_z, grid_t), dim=1)

    def grid_to_points(self, value: Tensor) -> Tuple[Tensor, List[int]]:
        r"""Convert from grid-based (image) to point-based representation.

        Parameters
        ----------
        value : Tensor
            Grid tensor of shape :math:`(B, C, X, Y, Z, T)`.

        Returns
        -------
        Tuple[Tensor, List[int]]
            Tuple of (flattened tensor, original shape).
        """
        y_shape = list(value.size())
        output = torch.permute(value, (0, 2, 3, 4, 5, 1))
        return output.reshape(-1, output.size(-1)), y_shape

    def points_to_grid(self, value: Tensor, shape: List[int]) -> Tensor:
        r"""Convert from point-based to grid-based (image) representation.

        Parameters
        ----------
        value : Tensor
            Point tensor of shape :math:`(B \times X \times Y \times Z \times T, C)`.
        shape : List[int]
            Original grid shape as ``[B, C, X, Y, Z, T]``.

        Returns
        -------
        Tensor
            Grid tensor of shape :math:`(B, C, X, Y, Z, T)`.
        """
        output = value.reshape(
            shape[0], shape[2], shape[3], shape[4], shape[5], value.size(-1)
        )
        return torch.permute(output, (0, 5, 1, 2, 3, 4))


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        self.operation = FNO4DEncoder(in_channels=4, num_fno_layers=2, fno_layer_size=8, num_fno_modes=self.profile["modes"], padding=2)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        return self.operation(*inputs)
