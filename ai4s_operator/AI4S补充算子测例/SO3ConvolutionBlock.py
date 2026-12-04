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
#
# This file contains code derived from `fairchem` found at
# https://github.com/facebookresearch/fairchem.
# Copyright (c) [2025] Meta, Inc. and its affiliates.
# Licensed under MIT License.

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

"""SO3ConvolutionBlock

Source: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/physicsnemo/experimental/nn/symmetry/so3_block.py#L53
Applies the source degree-wise equivariant projections and the SiLU/sigmoid gate network, preserving the valid spherical grid positions.
"""

from __future__ import annotations

import torch
from torch import nn
import math
from typing import Callable
from torch import Tensor

PROFILES = {'l2-128': {'batch': 128, 'channels': 8, 'order': 2}, 'l3-512': {'batch': 512, 'channels': 16, 'order': 3}}
DEFAULT_PROFILE = 'l2-128'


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
    width = profile["order"] + 1
    return [torch.randn(profile["batch"], width, width, 2, profile["channels"], generator=generator)]


def make_grid_mask(lmax: int, mmax: int) -> Bool[torch.Tensor, "lmax_p1 mmax_p1"]:
    """Create a boolean mask for valid (l, m) pairs.

    For spherical harmonics, a coefficient Y_l^m exists only when |m| <= l.
    This function creates a mask where mask[l, m] = True if m <= l.

    Parameters
    ----------
    lmax : int
        Maximum degree of spherical harmonics. Must be non-negative.
    mmax : int
        Maximum order of spherical harmonics. Must satisfy 0 <= mmax <= lmax.

    Returns
    -------
    Bool[torch.Tensor, "lmax_p1 mmax_p1"]
        Boolean mask of shape [lmax+1, mmax+1] where mask[l, m] = True
        indicates a valid (l, m) pair (i.e., m <= l).

    Raises
    ------
    ValueError
        If lmax < 0, mmax < 0, or mmax > lmax.

    Examples
    --------
    >>> mask = make_grid_mask(lmax=3, mmax=2)
    >>> mask
    tensor([[ True, False, False],
            [ True,  True, False],
            [ True,  True,  True],
            [ True,  True,  True]])
    >>> # Row l=0 has only m=0 valid
    >>> # Row l=1 has m=0,1 valid
    >>> # Row l=2,3 have all m=0,1,2 valid

    Notes
    -----
    The mask is constructed by comparing a grid of m-values against l-values:
    mask[l, m] = (m <= l). This is equivalent to checking that each
    spherical harmonic coefficient Y_l^m is defined.
    """
    if lmax < 0:
        raise ValueError(f"lmax must be non-negative, got {lmax}")
    if mmax < 0:
        raise ValueError(f"mmax must be non-negative, got {mmax}")
    if mmax > lmax:
        raise ValueError(f"mmax ({mmax}) must be <= lmax ({lmax})")

    # Create coordinate grids
    l_indices = torch.arange(lmax + 1).unsqueeze(1)  # [lmax+1, 1]
    m_indices = torch.arange(mmax + 1).unsqueeze(0)  # [1, mmax+1]

    # mask[l, m] = True if m <= l
    mask = m_indices <= l_indices  # [lmax+1, mmax+1]

    return mask


class SO3LinearGrid(nn.Module):
    r"""SO(3) equivariant linear layer using grid layout.

    Applies separate linear transformations per spherical harmonic degree l,
    operating on coefficients arranged in an explicit grid layout.
    This preserves SO(3) equivariance because rotations only mix coefficients
    within the same l (they mix m values but not l values).

    The grid layout uses fixed-size tensors with masking to handle invalid
    (l, m) positions where m > l, enabling efficient vectorized operations.

    Parameters
    ----------
    in_channels : int
        Number of input feature channels per coefficient.
    out_channels : int
        Number of output feature channels per coefficient.
    lmax : int
        Maximum spherical harmonic degree.
    mmax : int
        Maximum spherical harmonic order. Must be <= lmax.
    bias : bool, optional
        If True, adds bias only to the (l=0, m=0, real) component.
        Default: True.

    Attributes
    ----------
    weight : nn.Parameter
        Weight matrix for each degree l. Shape: ``[lmax+1, out_channels, in_channels]``.
    bias : nn.Parameter or None
        Bias for the scalar (l=0, m=0, real) component. Shape: ``[out_channels]``.
    mask : torch.Tensor
        Float mask of shape ``[lmax+1, mmax+1]`` where 1.0 indicates valid
        (l, m) positions (i.e., m <= l), 0.0 otherwise.

    Notes
    -----
    Input tensor layout: ``[batch, lmax+1, mmax+1, 2, in_channels]``
        - batch: number of samples
        - lmax+1: degrees from l=0 to l=lmax
        - mmax+1: orders from m=0 to m=mmax
        - 2: real (index 0) and imaginary (index 1) components
        - in_channels: feature channels

    Output tensor layout: ``[batch, lmax+1, mmax+1, 2, out_channels]``

    Each degree l has its own weight matrix of shape ``[out_channels, in_channels]``.
    All m-values and real/imaginary components for a given l share the same weights.

    The bias is only added to the (l=0, m=0, real) position, which is the
    SO(3) scalar invariant. This preserves equivariance since higher-order
    spherical harmonics transform non-trivially under rotations.

    Positions where m > l are invalid and masked to zero. This is handled
    automatically via the validity mask.

    Examples
    --------
    >>> linear = SO3LinearGrid(
    ...     in_channels=64,
    ...     out_channels=128,
    ...     lmax=4,
    ...     mmax=2,
    ... )
    >>> # Input: [batch=10, lmax+1=5, mmax+1=3, 2, in_channels=64]
    >>> x = torch.randn(10, 5, 3, 2, 64)
    >>> out = linear(x)
    >>> out.shape
    torch.Size([10, 5, 3, 2, 128])

    See Also
    --------
    SO3ConvolutionBlock : SO(3) node-wise transformation layer using SO3LinearGrid.

    Forward
    -------
    x : Float[torch.Tensor, "batch lmax_plus_1 mmax_plus_1 2 in_channels"]
        Input tensor with spherical harmonic features in grid layout.
        Shape: ``[batch, lmax+1, mmax+1, 2, in_channels]``.

    Outputs
    -------
    Float[torch.Tensor, "batch lmax_plus_1 mmax_plus_1 2 out_channels"]
        Transformed features with shape ``[batch, lmax+1, mmax+1, 2, out_channels]``.
        The transformation applies degree-wise linear transforms where each
        degree l has its own weight matrix. Positions where m > l are masked
        to zero after the transformation.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        lmax: int,
        mmax: int,
        bias: bool = True,
    ) -> None:
        super().__init__()

        # Parameter validation
        if lmax < 0:
            raise ValueError(f"lmax must be non-negative, got {lmax}")
        if mmax < 0:
            raise ValueError(f"mmax must be non-negative, got {mmax}")
        if mmax > lmax:
            raise ValueError(f"mmax ({mmax}) must be <= lmax ({lmax})")
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}")
        if out_channels <= 0:
            raise ValueError(f"out_channels must be positive, got {out_channels}")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.lmax = lmax
        self.mmax = mmax

        # Weight matrix for each l: shape [lmax+1, out_channels, in_channels]
        # Using [out, in] ordering to match nn.Linear convention for einsum
        self.weight = nn.Parameter(torch.empty(lmax + 1, out_channels, in_channels))

        # Bias only for (l=0, m=0, real) - the scalar invariant
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)

        # Initialize weights
        self.reset_parameters()

        # Create and register the validity mask for (l, m) positions
        # mask[l, m] = 1.0 if m <= l (valid position), 0.0 otherwise
        mask = make_grid_mask(lmax, mmax).float()
        self.register_buffer("mask", mask, persistent=False)

    def reset_parameters(self) -> None:
        """Initialize parameters using uniform distribution.

        Uses uniform(-1/sqrt(in_channels), 1/sqrt(in_channels)).
        """
        bound = 1 / math.sqrt(self.in_channels)
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(
        self,
        x: Float[torch.Tensor, "batch lmax_plus_1 mmax_plus_1 2 in_channels"],
    ) -> Float[torch.Tensor, "batch lmax_plus_1 mmax_plus_1 2 out_channels"]:
        # Apply linear transformation via einsum
        # x: [batch, lmax+1, mmax+1, 2, in_channels]
        # weight: [lmax+1, out_channels, in_channels]
        # out: [batch, lmax+1, mmax+1, 2, out_channels]
        # einsum contracts over in_channels, uses l to select weights,
        # and broadcasts over m and r (real/imag)
        out = torch.einsum("blmrc,loc->blmro", x, self.weight)

        # Add bias only to (l=0, m=0, real) - the scalar invariant
        if self.bias is not None:
            out[:, 0, 0, 0, :] = out[:, 0, 0, 0, :] + self.bias

        # Apply mask for invalid (l, m) positions where m > l
        # mask: [lmax+1, mmax+1] -> broadcast to [1, lmax+1, mmax+1, 1, 1]
        mask: torch.Tensor = self.mask.to(dtype=x.dtype)  # type: ignore[assignment]
        out = out * mask[None, :, :, None, None]

        return out

    def extra_repr(self) -> str:
        """Return a string with extra representation info."""
        return (
            f"in_channels={self.in_channels}, "
            f"out_channels={self.out_channels}, "
            f"lmax={self.lmax}, "
            f"mmax={self.mmax}, "
            f"bias={self.bias is not None}"
        )


class GateActivation(nn.Module):
    r"""Gated activation for grid-layout equivariant features.

    Applies different activations based on spherical harmonic degree:
    - l=0 (scalars): Nonlinear activation
    - l>0 (vectors/tensors): Multiplication by learned gates passed through sigmoid

    This preserves SO(2) equivariance because:
    - l=0 features are invariant under rotation, so any pointwise activation preserves this
    - l>0 features are scaled by invariant scalars (gates), which commutes with rotation

    The gates are extracted from the input tensor itself, embedded in the channel
    dimension at the (l=0, m=0, real=0) position. This is the typical output format
    from ``SO2Convolution`` with ``produce_gates=True``, which produces both the
    main feature channels and additional gate channels in a single tensor.

    Parameters
    ----------
    lmax : int
        Maximum spherical harmonic degree. Must be >= 1 (need at least one
        gated degree for this activation to be meaningful).
    mmax : int
        Maximum spherical harmonic order. Must satisfy 0 <= mmax <= lmax.
    channels : int
        Number of output feature channels (not including gates).

    Attributes
    ----------
    l0_mask : torch.Tensor
        Mask selecting l=0 positions. Shape: [lmax+1, 1, 1, 1].
    gate_indices : torch.Tensor
        Index mapping from l to gate index. Shape: [lmax+1].
    validity_mask : torch.Tensor
        Mask for valid (l, m) positions. Shape: [lmax+1, mmax+1].
    m0_imag_mask : torch.Tensor
        Mask zeroing m=0 imaginary component. Shape: [1, 1, mmax+1, 2, 1].

    Examples
    --------
    >>> # Typical usage with SO2Convolution
    >>> # conv = SO2Convolution(in_channels=64, out_channels=64, lmax=4, mmax=2,
    >>> #                       produce_gates=True)
    >>> act = GateActivation(lmax=4, mmax=2, channels=64)
    >>>
    >>> # Input has embedded gates: 64 feature channels + 4*64 gate channels = 320
    >>> x = torch.randn(100, 5, 3, 2, 320)  # [batch, lmax+1, mmax+1, 2, channels_with_gates]
    >>> out = act(x)  # Output: [100, 5, 3, 2, 64] (gates consumed)
    >>> out.shape
    torch.Size([100, 5, 3, 2, 64])

    Notes
    -----
    Input tensor layout: [batch, lmax+1, mmax+1, 2, channels + gate_channels]
        - batch: number of samples/edges
        - lmax+1: degrees from l=0 to l=lmax
        - mmax+1: orders from m=0 to m=mmax
        - 2: real (index 0) and imaginary (index 1) components
        - channels + gate_channels: first ``channels`` are features,
          remaining ``lmax * channels`` are gates

    The gates are extracted from the (l=0, m=0, real=0) position in the input
    tensor. The first ``channels`` values at this position are the l=0 features,
    and the remaining ``lmax * channels`` values are the gates for l>0 degrees.

    Output tensor layout: [batch, lmax+1, mmax+1, 2, channels]
        - Same structure as input but without the gate channels
        - Gate channels are consumed during the activation, not passed through

    See Also
    --------
    SO2Convolution - SO2-preserving linear transformation layer.

    Forward
    -------
    x : Float[Tensor, "batch lmax_plus_1 mmax_plus_1 2 channels_with_gates"]
        Input features with shape [batch, lmax+1, mmax+1, 2, channels + gate_channels].
        The dimension of size 2 contains real (index 0) and imaginary
        (index 1) components. The last dimension contains both the feature
        channels (first ``channels`` values) and gate channels (remaining
        ``lmax * channels`` values).

    Outputs
    -------
    Float[Tensor, "batch lmax_plus_1 mmax_plus_1 2 channels"]
        Activated features with shape [batch, lmax+1, mmax+1, 2, channels].
        - l=0 positions have a nonlinearity applied
        - l>0 positions are scaled by sigmoid(gates)
        - Invalid (l,m) positions (where m > l) are zero
        - m=0 imaginary components are zero
        - Gate channels are consumed (not in output)
    """

    def __init__(
        self, lmax: int, mmax: int, channels: int, activation: str | Callable = "silu"
    ) -> None:
        super().__init__()

        if lmax < 1:
            raise ValueError(f"lmax must be >= 1 for gated activation, got {lmax}")
        if mmax < 0:
            raise ValueError(f"mmax must be non-negative, got {mmax}")
        if mmax > lmax:
            raise ValueError(f"mmax ({mmax}) must be <= lmax ({lmax})")
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}")

        self.lmax = lmax
        self.mmax = mmax
        self.channels = channels

        # Mask for l=0 positions: 1 at l=0, 0 elsewhere
        # Shape: [lmax+1, 1, 1, 1] for broadcasting over [batch, lmax+1, mmax+1, 2, channels]
        l0_mask = torch.zeros(lmax + 1, 1, 1, 1)
        l0_mask[0] = 1.0
        self.register_buffer("l0_mask", l0_mask, persistent=True)

        # Index mapping: l -> gate index
        # l=0 maps to 0 (unused, will be masked out)
        # l=1 maps to 0, l=2 maps to 1, ..., l=lmax maps to lmax-1
        # Using clamp to handle l=0 safely
        gate_indices = torch.arange(lmax + 1).clamp(min=1) - 1
        self.register_buffer("gate_indices", gate_indices, persistent=True)

        # Validity mask for (l, m) positions where m <= l
        # Shape: [lmax+1, mmax+1]
        validity_mask = make_grid_mask(lmax, mmax).float()
        self.register_buffer("validity_mask", validity_mask, persistent=True)

        # Mask to zero out m=0 imaginary component
        # Shape: [1, 1, mmax+1, 2, 1] for broadcasting
        m0_imag_mask = torch.ones(1, 1, mmax + 1, 2, 1)
        m0_imag_mask[:, :, 0, 1, :] = 0.0
        self.register_buffer("m0_imag_mask", m0_imag_mask, persistent=True)

        # Activation functions
        if isinstance(activation, Callable):
            self.scalar_act = activation
        elif isinstance(activation, str):
            self.scalar_act = nn.SiLU()
        else:
            raise RuntimeError(
                f"GateActivation supports Callable or str specification of activation functions. Got {activation}."
            )
        self.gate_act = nn.Sigmoid()

    @property
    def gate_channels(self) -> int:
        """Number of gate channels (lmax * channels)."""
        return self.lmax * self.channels

    @property
    def total_in_channels(self) -> int:
        """Total input channels including embedded gates."""
        return self.channels + self.gate_channels

    def forward(
        self,
        x: Float[Tensor, "batch lmax_plus_1 mmax_plus_1 2 channels_with_gates"],
    ) -> Float[Tensor, "batch lmax_plus_1 mmax_plus_1 2 channels"]:
        # Validate input channel dimension (skip during torch.compile for performance)
        if not torch.compiler.is_compiling():
            expected_in_channels = self.total_in_channels
            if x.shape[-1] != expected_in_channels:
                raise ValueError(
                    f"Expected input with {expected_in_channels} channels "
                    f"(channels={self.channels} + gate_channels={self.gate_channels}), "
                    f"got {x.shape[-1]}"
                )

        batch = x.shape[0]

        # Equivalent to a split, but easier to read
        # Extract gates from embedded channels at (l=0, m=0, real=0)
        gates = x[:, 0, 0, 0, self.channels :]  # [batch, lmax * channels]

        # Extract main features (i.e. not the gate channels)
        x_features = x[..., : self.channels]  # [batch, lmax+1, mmax+1, 2, channels]

        # Zero out m=0 imaginary component before processing
        x_features = x_features * self.m0_imag_mask

        # Zero out m=0 imaginary component before processing
        x_features = x_features * self.m0_imag_mask

        # Process gates: [batch, lmax * channels] -> [batch, lmax, channels]
        gates = gates.view(batch, self.lmax, self.channels)
        gates = self.gate_act(gates)

        # Expand gates to match grid layout
        # gate_indices maps each l to its gate index (l-1 for l>0, 0 for l=0)
        # Result shape: [batch, lmax+1, channels]
        expanded_gates = gates[:, self.gate_indices, :]

        # Add dimensions for broadcasting over m and real/imag
        # Shape: [batch, lmax+1, 1, 1, channels]
        expanded_gates = expanded_gates[:, :, None, None, :]

        # Compute l>0 mask (complement of l0_mask)
        lgt0_mask = 1.0 - self.l0_mask

        # Apply activations using masks (no branching for torch.compile compatibility)
        # l=0: nonlinear activation (scalar features)
        # l>0: gate multiplication (preserves equivariance)
        output = (
            self.scalar_act(x_features) * self.l0_mask  # l=0 contribution
            + x_features * expanded_gates * lgt0_mask  # l>0 contribution
        )

        # Apply validity mask to zero invalid (l, m) positions
        output = output * self.validity_mask[None, :, :, None, None]

        # Zero out m=0 imaginary component
        output = output * self.m0_imag_mask

        return output

    def extra_repr(self) -> str:
        """Return string representation of layer parameters."""
        return f"lmax={self.lmax}, mmax={self.mmax}, channels={self.channels}"


class _ActivatedLinear(nn.Module):
    def __init__(self, inputs, outputs, active):
        super().__init__()
        self.linear = nn.Linear(inputs, outputs)
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self.activation_fn = nn.SiLU() if active else nn.Identity()

    def forward(self, x):
        return self.activation_fn(self.linear(x))


class FullyConnected(nn.Module):
    """Fixed default eager MLP configuration used in the benchmark."""
    def __init__(self, in_features, layer_size, out_features, num_layers, activation_fn='silu'):
        super().__init__()
        if activation_fn != 'silu':
            raise ValueError('This benchmark uses the SiLU scalar network')
        self.layers = nn.ModuleList(_ActivatedLinear(in_features if i == 0 else layer_size, layer_size, True)
                                    for i in range(num_layers))
        self.final_layer = _ActivatedLinear(layer_size, out_features, False)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.final_layer(x)



class SO3ConvolutionBlock(nn.Module):
    r"""SO(3) block-wise transformation layer using grid layout.

    This module applies block-wise transformations in the spectral
    domain using SO(3) linear layers with gated activations. It serves as a
    feed-forward block in equivariant architectures.

    The architecture is: SO3Linear -> GateActivation -> SO3Linear

    Gates are computed from the scalar (l=0, m=0, real) component of the input
    via a small MLP, then used to modulate higher-order features.

    Parameters
    ----------
    in_channels : int
        Number of input/output feature channels.
    hidden_channels : int
        Number of hidden channels in the intermediate representation.
    lmax : int
        Maximum spherical harmonic degree. Must be >= 1.
    mmax : int
        Maximum spherical harmonic order. Must satisfy 0 <= mmax <= lmax.
    num_hidden_layers : int
        Number of hidden layers in then fully connected scalar
        transformation.
    **fc_kwargs
        Extra arguments are unpacked into the creation of
        :class:FullyConnected

    Attributes
    ----------
    num_gates : int
        Number of gate channels: lmax * hidden_channels.
    scalar_mlp : nn.Sequential
        MLP computing gates from scalar input features.
    so3_linear_1 : SO3LinearGrid
        First SO(3) equivariant linear layer.
    act : GateActivation
        Gated activation layer.
    so3_linear_2 : SO3LinearGrid
        Second SO(3) equivariant linear layer.

    Notes
    -----
    Input tensor layout: ``[batch, lmax+1, mmax+1, 2, in_channels]``
        - batch: number of elements
        - lmax+1: degrees from l=0 to l=lmax
        - mmax+1: orders from m=0 to m=mmax
        - 2: real (index 0) and imaginary (index 1) components
        - in_channels: feature channels

    Output tensor layout: ``[batch, lmax+1, mmax+1, 2, in_channels]``
        - Same shape as input (residual-friendly)

    The gate computation extracts scalar features from position (l=0, m=0, real),
    passes them through a Linear -> SiLU network, and embeds the resulting gates
    into the hidden representation for the GateActivation to consume.

    Examples
    --------
    >>> block = SO3ConvolutionBlock(
    ...     in_channels=64,
    ...     hidden_channels=128,
    ...     lmax=4,
    ...     mmax=2,
    ... )
    >>> # Input: [num_elements, lmax+1, mmax+1, 2, in_channels]
    >>> x = torch.randn(100, 5, 3, 2, 64)
    >>> out = block(x)
    >>> out.shape
    torch.Size([100, 5, 3, 2, 64])

    See Also
    --------
    SO3LinearGrid : SO(3) equivariant linear layer.
    GateActivation : Gated activation for equivariant features.
    physicsnemo.models.mlp.FullyConnected : MLP Block used for scalar transforms.

    Forward
    -------
    x : Float[torch.Tensor, "batch lmax_plus_1 mmax_plus_1 2 in_channels"]
        Input tensor with shape ``[batch, lmax+1, mmax+1, 2, in_channels]``.

    Outputs
    -------
    Float[torch.Tensor, "batch lmax_plus_1 mmax_plus_1 2 in_channels"]
        Transformed tensor with same shape as input. The transformation applies
        SO3Linear -> GateActivation -> SO3Linear, where gates are computed from
        scalar (l=0, m=0, real) features via a small MLP.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        lmax: int,
        mmax: int,
        num_hidden_layers: int = 3,
        **fc_kwargs,
    ) -> None:
        fc_kwargs.setdefault("activation_fn", "silu")
        super().__init__()

        # Validate parameters
        if lmax < 1:
            raise ValueError(f"lmax must be >= 1 for SO3ConvolutionBlock, got {lmax}")
        if mmax < 0:
            raise ValueError(f"mmax must be non-negative, got {mmax}")
        if mmax > lmax:
            raise ValueError(f"mmax ({mmax}) must be <= lmax ({lmax})")
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}")
        if hidden_channels <= 0:
            raise ValueError(f"hidden_channels must be positive, got {hidden_channels}")

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.lmax = lmax
        self.mmax = mmax

        # Number of gates needed: one per l>0 degree, times hidden_channels
        self.num_gates = lmax * hidden_channels

        # Scalar MLP to compute gates from l=0 scalar features
        # Input: in_channels (from x[:, 0, 0, 0, :])
        # Output: lmax * hidden_channels (gates for degrees l=1..lmax)
        self.scalar_mlp = FullyConnected(
            in_features=in_channels,
            layer_size=hidden_channels,
            out_features=self.num_gates,
            num_layers=num_hidden_layers,
            **fc_kwargs,
        )

        # SO3 linear layers
        self.so3_linear_1 = SO3LinearGrid(
            in_channels=in_channels,
            out_channels=hidden_channels,
            lmax=lmax,
            mmax=mmax,
            bias=True,
        )

        # Gated activation expects input with embedded gates
        self.act = GateActivation(
            lmax=lmax,
            mmax=mmax,
            channels=hidden_channels,
        )

        self.so3_linear_2 = SO3LinearGrid(
            in_channels=hidden_channels,
            out_channels=in_channels,
            lmax=lmax,
            mmax=mmax,
            bias=True,
        )

    def forward(
        self,
        x: Float[torch.Tensor, "batch lmax_plus_1 mmax_plus_1 2 in_channels"],
    ) -> Float[torch.Tensor, "batch lmax_plus_1 mmax_plus_1 2 in_channels"]:
        batch = x.shape[0]

        # Extract scalar features (l=0, m=0, real component)
        scalars = x[:, 0, 0, 0, :]  # [batch, in_channels]

        # Compute gates from scalar features
        gates = self.scalar_mlp(scalars)  # [batch, lmax * hidden_channels]

        # Apply first SO3 linear
        h = self.so3_linear_1(x)  # [batch, lmax+1, mmax+1, 2, hidden_channels]

        # Embed gates into hidden representation
        # Create tensor with space for gates
        total_channels = self.hidden_channels + self.num_gates
        h_with_gates = torch.zeros(
            batch,
            self.lmax + 1,
            self.mmax + 1,
            2,
            total_channels,
            dtype=h.dtype,
            device=h.device,
        )

        # Copy hidden features
        h_with_gates[..., : self.hidden_channels] = h

        # Embed gates at (l=0, m=0, real=0) position
        h_with_gates[:, 0, 0, 0, self.hidden_channels :] = gates

        # Apply gated activation (consumes the embedded gates)
        h = self.act(h_with_gates)  # [batch, lmax+1, mmax+1, 2, hidden_channels]

        # Apply second SO3 linear
        out = self.so3_linear_2(h)  # [batch, lmax+1, mmax+1, 2, in_channels]

        return out

    def extra_repr(self) -> str:
        """Return string representation of layer parameters."""
        return (
            f"in_channels={self.in_channels}, "
            f"hidden_channels={self.hidden_channels}, "
            f"lmax={self.lmax}, "
            f"mmax={self.mmax}"
        )


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        channels = self.profile['channels']
        order = self.profile['order']
        self.operation = SO3ConvolutionBlock(channels, channels, order, order)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        return self.operation(*inputs)
