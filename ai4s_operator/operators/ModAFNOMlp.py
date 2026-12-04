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

"""ModAFNOMlp

Source: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/physicsnemo/nn/module/afno_layers.py#L490
PhysicsNeMo AFNO conditioning and scale-shift paths, sliced from the eager torch implementation.
"""

from __future__ import annotations

import torch
from torch import nn
import itertools
import torch.nn.functional as F
from torch import Tensor

te = None

PROFILES = {'grid-16': {'side': 16, 'width': 16}, 'grid-32': {'side': 32, 'width': 32}}
DEFAULT_PROFILE = 'grid-16'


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
    n, width = profile["side"], profile["width"]
    return [torch.randn(2, n, n, width, generator=generator), torch.randn(2, 16, generator=generator)]


class Mlp(nn.Module):
    """Multi-layer perceptron with configurable architecture.

    Supports arbitrary depth, dropout, batch normalization, spectral
    normalization, bias control, and optional Transformer Engine linear
    layers.

    Parameters
    ----------
    in_features : int
        Number of input features.
    hidden_features : int | list[int] | None, optional
        Hidden layer dimension(s). Can be:
        - ``int``: Single hidden layer with this dimension
        - ``list[int]``: Multiple hidden layers with specified dimensions
        - ``None``: Single hidden layer with ``in_features`` dimension
        Default is ``None``.
    out_features : int | None, optional
        Number of output features. If ``None``, defaults to ``in_features``.
        Default is ``None``.
    act_layer : nn.Module | type[nn.Module] | str, optional
        Activation function. Can be:
        - ``str``: Name of activation (e.g., ``"gelu"``, ``"relu"``, ``"silu"``)
        - ``type``: Activation class to instantiate (e.g., ``nn.GELU``)
        - ``nn.Module``: Pre-instantiated activation module
        Default is ``nn.GELU``.
    drop : float, optional
        Dropout rate applied after each hidden layer. Default is ``0.0``.
    final_dropout : bool, optional
        Whether to apply dropout after the final linear layer. Default is ``True``.
    bias : bool, optional
        Whether to include bias terms in the linear layers. Default is ``True``.
    use_batchnorm : bool, optional
        If ``True``, applies ``BatchNorm1d`` after each linear layer
        (including the output layer). Default is ``False``.
    spectral_norm : bool, optional
        If ``True``, applies spectral normalization to all linear layer
        weights, constraining the spectral norm to 1. Default is ``False``.
    use_te : bool, optional
        Whether to use Transformer Engine linear layers for optimized performance.
        Requires Transformer Engine to be installed. Default is ``False``.

    Examples
    --------
    >>> import torch
    >>> mlp = Mlp(in_features=64, hidden_features=128, out_features=32)
    >>> x = torch.randn(2, 64)
    >>> out = mlp(x)
    >>> out.shape
    torch.Size([2, 32])

    >>> mlp = Mlp(in_features=64, hidden_features=[128, 256, 128], out_features=32)
    >>> x = torch.randn(2, 64)
    >>> out = mlp(x)
    >>> out.shape
    torch.Size([2, 32])

    >>> # With batch normalization and spectral normalization
    >>> mlp = Mlp(
    ...     in_features=10,
    ...     hidden_features=[32, 16],
    ...     out_features=4,
    ...     use_batchnorm=True,
    ...     spectral_norm=True,
    ... )
    >>> mlp(torch.randn(8, 10)).shape
    torch.Size([8, 4])
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int | list[int] | None = None,
        out_features: int | None = None,
        act_layer: nn.Module | type[nn.Module] | str = nn.GELU,
        drop: float = 0.0,
        final_dropout: bool = True,
        bias: bool = True,
        use_batchnorm: bool = False,
        spectral_norm: bool = False,
        use_te: bool = False,
    ):
        super().__init__()

        self.use_te = use_te

        out_features = out_features or in_features

        if hidden_features is None:
            hidden_features = [in_features]
        elif isinstance(hidden_features, int):
            hidden_features = [hidden_features]

        ### Resolve activation
        if isinstance(act_layer, str):
            act_layer = get_activation(act_layer)
        elif isinstance(act_layer, nn.Module):
            pass
        else:
            act_layer = act_layer()
            if not isinstance(act_layer, nn.Module):
                raise ValueError(
                    f"Activation layer must be a string or a module, got {type(act_layer)}"
                )

        linear_layer = te.Linear if use_te else nn.Linear

        ### Build layers
        layers: list[nn.Module] = []
        dims = [in_features, *hidden_features, out_features]
        n_layers = len(dims) - 1

        for i, (in_dim, out_dim) in enumerate(itertools.pairwise(dims)):
            is_last = i == n_layers - 1
            linear = linear_layer(in_dim, out_dim, bias=bias)
            if spectral_norm:
                linear = nn.utils.parametrizations.spectral_norm(linear, name="weight")
            layers.append(linear)
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(out_dim))
            if not is_last:
                layers.append(act_layer)
            if drop != 0 and (not is_last or final_dropout):
                layers.append(nn.Dropout(drop))

        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the MLP.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(*, in_features)`` where ``*`` denotes
            any number of batch dimensions.

        Returns
        -------
        torch.Tensor
            Output tensor of shape ``(*, out_features)``.
        """
        return self.layers(x)

class AFNOMlp(nn.Module):
    r"""Fully-connected Multi-layer perception used inside AFNO.

    Parameters
    ----------
    in_features : int
        Input feature size.
    latent_features : int
        Latent feature size.
    out_features : int
        Output feature size.
    activation_fn : nn.Module, optional, default=nn.GELU()
        Activation function.
    drop : float, optional, default=0.0
        Drop out rate.

    Forward
    -------
    x : torch.Tensor
        Input tensor of shape :math:`(*, D_{in})` where :math:`D_{in}` is
        ``in_features``.

    Outputs
    -------
    torch.Tensor
        Output tensor of shape :math:`(*, D_{out})` where :math:`D_{out}` is
        ``out_features``.

    Examples
    --------
    >>> import torch
    >>> mlp = AFNOMlp(in_features=64, latent_features=128, out_features=64)
    >>> x = torch.randn(4, 32, 32, 64)
    >>> output = mlp(x)
    >>> output.shape
    torch.Size([4, 32, 32, 64])
    """

    def __init__(
        self,
        in_features: int,
        latent_features: int,
        out_features: int,
        activation_fn: nn.Module = nn.GELU(),
        drop: float = 0.0,
    ):
        super().__init__()
        self.fc1 = nn.Linear(in_features, latent_features)
        self.act = activation_fn
        self.fc2 = nn.Linear(latent_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Float[Tensor, "*dims D_in"]) -> Float[Tensor, "*dims D_out"]:
        r"""Forward pass of the MLP."""
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class ScaleShiftMlp(nn.Module):
    r"""MLP used to compute the scale and shift parameters of the ModAFNO block.

    Parameters
    ----------
    in_features : int
        Input feature size.
    out_features : int
        Output feature size.
    hidden_features : int, optional
        Hidden feature size. Defaults to ``2 * out_features``.
    hidden_layers : int, optional, default=0
        Number of hidden layers.
    activation_fn : Type[nn.Module], optional, default=nn.GELU
        Activation function class.

    Forward
    -------
    x : torch.Tensor
        Input tensor of shape :math:`(B, D_{in})`.

    Outputs
    -------
    Tuple[torch.Tensor, torch.Tensor]
        Tuple of (scale, shift) tensors, each of shape :math:`(B, D_{out})`.
        Scale is offset by 1, i.e., ``(1 + scale, shift)``.

    Examples
    --------
    >>> import torch
    >>> mlp = ScaleShiftMlp(in_features=64, out_features=128)
    >>> x = torch.randn(4, 64)
    >>> scale, shift = mlp(x)
    >>> scale.shape, shift.shape
    (torch.Size([4, 128]), torch.Size([4, 128]))

    See Also
    --------
    :class:`~physicsnemo.nn.module.mlp_layers.Mlp` :
        The MLP used internally to produce the concatenated (scale, shift) vector.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_features: Union[int, None] = None,
        hidden_layers: int = 0,
        activation_fn: Type[nn.Module] = nn.GELU,
    ):
        super().__init__()
        if hidden_features is None:
            hidden_features = out_features * 2
        # Build hidden dims: one layer by default, plus hidden_layers extra
        hidden_dims = [hidden_features] * (hidden_layers + 1)
        self.net = Mlp(
            in_features=in_features,
            hidden_features=hidden_dims,
            out_features=out_features * 2,
            act_layer=activation_fn,
            drop=0.0,
            final_dropout=False,
        )

    def forward(
        self, x: Float[Tensor, "B D_in"]
    ) -> tuple[Float[Tensor, "B D_out"], Float[Tensor, "B D_out"]]:
        r"""Forward pass computing scale and shift parameters."""
        (scale, shift) = torch.chunk(self.net(x), 2, dim=1)
        return (1 + scale, shift)


class ModAFNOMlp(AFNOMlp):
    r"""Modulated MLP used inside ModAFNO.

    Extends :class:`AFNOMlp` with scale-shift modulation based on a conditioning
    embedding.

    Parameters
    ----------
    in_features : int
        Input feature size.
    latent_features : int
        Latent feature size.
    out_features : int
        Output feature size.
    mod_features : int
        Modulation embedding feature size.
    activation_fn : nn.Module, optional, default=nn.GELU()
        Activation function.
    drop : float, optional, default=0.0
        Drop out rate.
    scale_shift_kwargs : dict, optional
        Options to the MLP that computes the scale-shift parameters.

    Forward
    -------
    x : torch.Tensor
        Input tensor of shape :math:`(*, D_{in})`.
    mod_embed : torch.Tensor
        Modulation embedding of shape :math:`(B, D_{mod})`.

    Outputs
    -------
    torch.Tensor
        Output tensor of shape :math:`(*, D_{out})`.

    Examples
    --------
    >>> import torch
    >>> mlp = ModAFNOMlp(
    ...     in_features=64, latent_features=128, out_features=64, mod_features=32
    ... )
    >>> x = torch.randn(4, 16, 16, 64)
    >>> mod_embed = torch.randn(4, 32)
    >>> output = mlp(x, mod_embed)
    >>> output.shape
    torch.Size([4, 16, 16, 64])
    """

    def __init__(
        self,
        in_features: int,
        latent_features: int,
        out_features: int,
        mod_features: int,
        activation_fn: nn.Module = nn.GELU(),
        drop: float = 0.0,
        scale_shift_kwargs: Union[dict, None] = None,
    ):
        super().__init__(
            in_features=in_features,
            latent_features=latent_features,
            out_features=out_features,
            activation_fn=activation_fn,
            drop=drop,
        )
        if scale_shift_kwargs is None:
            scale_shift_kwargs = {}
        self.scale_shift = ScaleShiftMlp(
            mod_features, latent_features, **scale_shift_kwargs
        )

    def forward(
        self,
        x: Float[Tensor, "*dims D_in"],
        mod_embed: Float[Tensor, "B D_mod"],
    ) -> Float[Tensor, "*dims D_out"]:
        r"""Forward pass with modulation."""
        # Compute scale and shift from modulation embedding
        (scale, shift) = self.scale_shift(mod_embed)

        scale_shift_shape = (scale.shape[0],) + (1,) * (x.ndim - 2) + (scale.shape[1],)
        scale = scale.view(*scale_shift_shape)
        shift = shift.view(*scale_shift_shape)

        # Apply modulated MLP
        x = self.fc1(x)
        x = x * scale + shift
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        width = self.profile["width"]
        self.operation = ModAFNOMlp(width, 2 * width, width, 16)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        return self.operation(*inputs)
