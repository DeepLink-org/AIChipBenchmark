# ignore_header_test
# ruff: noqa: E402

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

"""TransolverBlock

Source: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/physicsnemo/models/transolver/transolver.py#L142
Original non-Transformer-Engine Transolver block, including physics attention, normalization, residual and MLP.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from torch.autograd.profiler import record_function
from torch.distributed.tensor.placement_types import Replicate

te = None
import itertools
import importlib
TE_AVAILABLE = False

import torch
from torch import nn

PROFILES = {'mesh-128': {'nodes': 128, 'channels': 32}, 'mesh-1024': {'nodes': 1024, 'channels': 64}}
DEFAULT_PROFILE = 'mesh-128'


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
    return [torch.randn(1, profile["nodes"], profile["channels"], generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        self.operation = TransolverBlock(num_heads=4, hidden_dim=self.profile["channels"],
                                                    dropout=0.0, slice_num=16, use_te=False)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        return self.operation(*inputs)

def rearrange(x, pattern, **sizes):
    pattern = pattern.strip()
    if pattern == "B N (H D) -> B N H D":
        return x.unflatten(-1, (sizes["H"], sizes["D"]))
    if pattern in ("B (H D) h w -> B (h w) H D", "B (H D) h w d -> B (h w d) H D"):
        return x.flatten(2).transpose(1, 2).unflatten(-1, (sizes["H"], sizes["D"]))
    if pattern == "b h s (t d) -> t b s h d":
        return x.unflatten(-1, (sizes["t"], sizes["d"])).permute(3, 0, 2, 1, 4)
    if pattern == "b h s (t d) -> b h s t d":
        return x.unflatten(-1, (sizes["t"], sizes["d"]))
    if pattern == "b s (h d) -> b h s d":
        return x.unflatten(-1, (sizes["h"], sizes["d"])).transpose(1, 2)
    if pattern == "b t h d -> b t (h d)":
        return x.flatten(2)
    raise ValueError(f"Unknown projection layout {pattern!r}")


def gumbel_softmax(
    logits: Float[torch.Tensor, "... num_categories"],
    tau: torch.Tensor | float = 1.0,
) -> Float[torch.Tensor, "... num_categories"]:
    r"""
    Implementation of Gumbel Softmax from Transolver++.

    Applies a differentiable approximation to sampling from a categorical
    distribution using the Gumbel-Softmax trick.

    Original code: https://github.com/thuml/Transolver_plus/blob/main/models/Transolver_plus.py#L69

    Parameters
    ----------
    logits : torch.Tensor
        Input logits tensor of shape :math:`(*, K)` where :math:`K` is the
        number of categories.
    tau : torch.Tensor | float, optional, default=1.0
        Temperature parameter. Lower values make the distribution more
        concentrated.

    Returns
    -------
    torch.Tensor
        Gumbel-Softmax output of the same shape as ``logits``.
    """
    # Sample Gumbel noise
    u = torch.rand_like(logits)
    gumbel_noise = -torch.log(-torch.log(u + 1e-8) + 1e-8)

    # Add noise and apply temperature-scaled softmax
    y = logits + gumbel_noise
    y = y / tau
    y = torch.nn.functional.softmax(y, dim=-1)

    return y

def _project_input(
    x: torch.Tensor,
    project_x: nn.Module,
    heads: int,
    dim_head: int,
    pattern: str,
    project_fx: nn.Module | None = None,
) -> (
    Float[torch.Tensor, "B N H D"]
    | tuple[
        Float[torch.Tensor, "B N H D"],
        Float[torch.Tensor, "B N H D"],
    ]
):
    r"""Project input through one or two learned layers and rearrange to multi-head format.

    Universal building block for the ``(B, N, C) -> (B, N, H, D)`` projection
    used by low attention mechanism in the repo: slice-based (Transolver /
    GALE), FLARE, and future linear-attention variants.

    For structured grids the caller reshapes to spatial layout *before* calling
    this function and passes the appropriate einops ``pattern``; the output is
    always ``(B, N, H, D)`` with tokens in position 1, preserving
    domain-parallel sharding over N.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor. For irregular meshes this is ``(B, N, C)``; for
        structured grids it has already been reshaped to conv-friendly layout
        (e.g. ``(B, C, H_s, W_s)``).
    project_x : nn.Module
        Primary projection layer (``nn.Linear``, ``nn.Conv2d``, etc.).
    heads : int
        Number of attention heads ``H``.
    dim_head : int
        Dimension per head ``D``.
    pattern : str
        Einops rearrange pattern that maps the projection output to
        ``(B, N, H, D)``.  Examples:

        - ``"B N (H D) -> B N H D"`` for linear projection
        - ``"B (H D) h w -> B (h w) H D"`` for 2-D convolution
        - ``"B (H D) h w d -> B (h w d) H D"`` for 3-D convolution
    project_fx : nn.Module or None, optional
        If provided, a second projection is applied to ``x`` and the function
        returns a ``(px, pfx)`` tuple.  Omit for single-projection callers
        (Transolver++ ``plus=True``, FLARE, etc.).  Default is ``None``.

    Returns
    -------
    torch.Tensor or tuple[torch.Tensor, torch.Tensor]
        Single tensor of shape :math:`(B, N, H, D)` when ``project_fx`` is
        ``None``; otherwise a tuple ``(px, pfx)`` both of shape
        :math:`(B, N, H, D)`.
    """
    px = rearrange(project_x(x), pattern, H=heads, D=dim_head)
    if project_fx is None:
        return px
    return px, rearrange(project_fx(x), pattern, H=heads, D=dim_head)


def _compute_slices_from_projections(
    slice_projections: Float[torch.Tensor, "B N H S"],
    fx: Float[torch.Tensor, "B N H D"],
    temperature: torch.Tensor,
    plus: bool,
    proj_temperature: nn.Module | None = None,
) -> tuple[
    Float[torch.Tensor, "B N H S"],
    Float[torch.Tensor, "B H S D"],
]:
    r"""Compute slice weights and slice tokens from input projections.

    Standalone implementation of the temperature-scaled softmax slice
    aggregation used by :class:`PhysicsAttentionBase` and reusable by any
    module that needs the same project-to-slices-then-aggregate pattern
    (e.g. :class:`~physicsnemo.models.geotransolver.context_projector.ContextProjector`).

    In domain-parallel settings, this performs an implicit allreduce when
    summing over the sharded token dimension.

    Parameters
    ----------
    slice_projections : torch.Tensor
        Projected input of shape :math:`(B, N, H, S)` where :math:`H` is
        number of attention heads and :math:`S` is number of physics slices.
    fx : torch.Tensor
        Latent features of shape :math:`(B, N, H, D)` where :math:`D` is
        dimension per head.
    temperature : torch.Tensor
        Scalar temperature for softmax/gumbel, shape broadcastable to
        ``slice_projections`` (typically :math:`(1, 1, H, 1)`).
    plus : bool
        If ``True``, use Gumbel softmax with optional adaptive temperature.
    proj_temperature : nn.Module or None, optional
        If ``plus`` is ``True``, module mapping :math:`(B, N, H, D)` to
        adaptive temperature; ignored otherwise. Default is ``None``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        - ``slice_weights``: Shape :math:`(B, N, H, S)`, normalized weights
          for each slice per token.
        - ``slice_token``: Shape :math:`(B, H, S, D)`, aggregated features
          per slice.
    """
    # Compute temperature-scaled softmax over slices
    if plus and proj_temperature is not None:
        # Transolver++ uses learned per-token temperature
        temp = temperature + proj_temperature(fx)
        clamped_temp = torch.clamp(temp, min=0.01).to(slice_projections.dtype)
        slice_weights = gumbel_softmax(slice_projections, clamped_temp)  # (B, N, H, S)
    else:
        # Standard Transolver uses global temperature
        clamped_temp = torch.clamp(temperature, min=0.5, max=5).to(
            slice_projections.dtype
        )
        slice_weights = nn.functional.softmax(
            slice_projections / clamped_temp, dim=-1
        )  # (B, N, H, S)

    # Cast to the computation type (since the parameter is probably fp32)
    slice_weights = slice_weights.to(slice_projections.dtype)

    # Computing the slice tokens is a matmul followed by a normalization.
    # It can, unfortunately, overflow in reduced precision, so normalize first:
    slice_norm = slice_weights.sum(1) + 1e-2  # (B, H, S)
    # Sharded note: slice_norm will be a partial sum at this point.
    # That's because the we're summing over the tokens, which are distributed
    normed_weights = slice_weights / (slice_norm[:, None, :, :])
    # Normed weights has shape (B, N, H, S)

    # Sharded note: normed_weights will resolve the partial slice_norm
    # and the output normed_weights will be sharded.
    # fx has shape (B, N, H, D)
    # This matmul needs to contract over the tokens
    # This should produce an output with shape (B, H, S, D)

    # Like the weight norm, this sum is a **partial** sum since we are summing
    # over the tokens

    # Aggregate features: (B, N, H, S)^T @ (B, N, H, D) -> (B, H, S, D)
    slice_token = torch.matmul(
        normed_weights.permute(0, 2, 3, 1), fx.permute(0, 2, 1, 3)
    )

    # Return the original weights, not the normed weights:
    return slice_weights, slice_token


class PhysicsAttentionBase(nn.Module, ABC):
    r"""
    Base class for physics attention modules.

    This class implements the core physics attention mechanism that projects
    inputs onto learned physics-informed slices before applying attention.
    Subclasses implement domain-specific input projections.

    The physics attention mechanism consists of:

    1. Project inputs onto learned slice space
    2. Compute slice weights via temperature-scaled softmax
    3. Aggregate features for each slice
    4. Apply attention among slices
    5. Project attended features back to original space

    Parameters
    ----------
    dim : int
        Input feature dimension.
    heads : int
        Number of attention heads.
    dim_head : int
        Dimension per attention head.
    dropout : float
        Dropout rate.
    slice_num : int
        Number of physics slices.
    use_te : bool
        Whether to use transformer engine.
    plus : bool
        Whether to use Transolver++ variant.

    Forward
    -------
    x : torch.Tensor
        Input tensor of shape :math:`(B, N, C)` where :math:`B` is batch size,
        :math:`N` is number of tokens, and :math:`C` is feature dimension.

    Outputs
    -------
    torch.Tensor
        Output tensor of shape :math:`(B, N, C)`.

    See Also
    --------
    This is an abstract base class. Use one of the concrete implementations:

    - :class:`PhysicsAttentionIrregularMesh` for unstructured mesh data
    - :class:`PhysicsAttentionStructuredMesh2D` for 2D image-like data
    - :class:`PhysicsAttentionStructuredMesh3D` for 3D volumetric data
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        dropout: float,
        slice_num: int,
        use_te: bool,
        plus: bool,
    ):
        super().__init__()
        inner_dim = dim_head * heads
        self.dim = dim
        self.dim_head = dim_head
        self.heads = heads
        self.plus = plus
        self.scale = dim_head**-0.5
        self.use_te = use_te

        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        # Learnable temperature parameter for slice weighting
        self.temperature = nn.Parameter(torch.ones([1, 1, heads, 1]) * 0.5)

        if plus:
            # Transolver++ uses learned temperature projection
            linear_layer = te.Linear if self.use_te else nn.Linear
            self.proj_temperature = torch.nn.Sequential(
                linear_layer(self.dim_head, slice_num),
                nn.GELU(),
                linear_layer(slice_num, 1),
                nn.GELU(),
            )

        # Projection from head dimension to slice space
        if self.use_te:
            self.in_project_slice = te.Linear(dim_head, slice_num)
        else:
            self.in_project_slice = nn.Linear(dim_head, slice_num)

        # Initialize with orthogonal weights for better slice diversity
        for l_i in [self.in_project_slice]:
            torch.nn.init.orthogonal_(l_i.weight)

        # QKV projection for slice attention
        if not use_te:
            self.qkv_project = nn.Linear(dim_head, 3 * dim_head, bias=False)
        else:
            self.qkv_project = te.Linear(dim_head, 3 * dim_head, bias=False)
            # Keep dropout in out_dropout so TE and PyTorch use the same dropout site.
            self.attn_fn = te.DotProductAttention(
                num_attention_heads=self.heads,
                kv_channels=self.dim_head,
                attention_dropout=0.0,
                qkv_format="bshd",
                softmax_scale=self.scale,
            )

        # Output projection
        if self.use_te:
            self.out_linear = te.Linear(inner_dim, dim)
        else:
            self.out_linear = nn.Linear(inner_dim, dim)

        self.out_dropout = nn.Dropout(dropout)

    @abstractmethod
    def project_input_onto_slices(
        self, x: Float[torch.Tensor, "B N C"]
    ) -> (
        Float[torch.Tensor, "B N H D"]
        | tuple[
            Float[torch.Tensor, "B N H D"],
            Float[torch.Tensor, "B N H D"],
        ]
    ):
        r"""
        Project input tensor onto the slice space.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape :math:`(B, N, C)`.

        Returns
        -------
        torch.Tensor | tuple[torch.Tensor, torch.Tensor]
            For Transolver++: single projected tensor of shape
            :math:`(B, N, H, D)` where :math:`H` is number of attention heads
            and :math:`D` is dimension per head.
            For standard Transolver: tuple of (x_mid, fx_mid) both of shape
            :math:`(B, N, H, D)`.
        """
        ...

    def _compute_slices_from_projections(
        self,
        slice_projections: Float[torch.Tensor, "B N H S"],
        fx: Float[torch.Tensor, "B N H D"],
    ) -> tuple[
        Float[torch.Tensor, "B N H S"],
        Float[torch.Tensor, "B H S D"],
    ]:
        r"""
        Compute slice weights and slice tokens from input projections.

        This method computes soft assignments of tokens to physics slices using
        temperature-scaled softmax, then aggregates features for each slice.

        In domain-parallel settings, this performs an implicit allreduce when
        summing over the sharded token dimension.

        Delegates to the module-level
        :func:`_compute_slices_from_projections` free function.

        Parameters
        ----------
        slice_projections : torch.Tensor
            Projected input of shape :math:`(B, N, H, S)` where :math:`H` is
            number of attention heads and :math:`S` is number of physics slices.
        fx : torch.Tensor
            Latent features of shape :math:`(B, N, H, D)` where :math:`D` is
            dimension per head.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            - ``slice_weights``: Shape :math:`(B, N, H, S)`, normalized weights
              for each slice per token.
            - ``slice_token``: Shape :math:`(B, H, S, D)`, aggregated features
              per slice.
        """
        proj_temp = getattr(self, "proj_temperature", None) if self.plus else None
        return _compute_slices_from_projections(
            slice_projections, fx, self.temperature, self.plus, proj_temp
        )

    def _compute_slice_attention_te(
        self, slice_tokens: Float[torch.Tensor, "B H S D"]
    ) -> Float[torch.Tensor, "B H S D"]:
        r"""
        Compute attention among slices using Transformer Engine.

        Parameters
        ----------
        slice_tokens : torch.Tensor
            Slice features of shape :math:`(B, H, S, D)`.

        Returns
        -------
        torch.Tensor
            Attended slice features of shape :math:`(B, H, S, D)`.
        """
        # Project to Q, K, V
        qkv = self.qkv_project(slice_tokens)
        qkv = rearrange(qkv, "b h s (t d) -> t b s h d", t=3, d=self.dim_head)
        q_slice_token, k_slice_token, v_slice_token = qkv.unbind(0)

        # Apply TE attention
        out_slice_token = self.attn_fn(q_slice_token, k_slice_token, v_slice_token)
        out_slice_token = rearrange(
            out_slice_token, "b s (h d) -> b h s d", h=self.heads, d=self.dim_head
        )

        return out_slice_token

    def _compute_slice_attention_sdpa(
        self, slice_tokens: Float[torch.Tensor, "B H S D"]
    ) -> Float[torch.Tensor, "B H S D"]:
        r"""
        Compute attention among slices using PyTorch SDPA.

        Parameters
        ----------
        slice_tokens : torch.Tensor
            Slice features of shape :math:`(B, H, S, D)`.

        Returns
        -------
        torch.Tensor
            Attended slice features of shape :math:`(B, H, S, D)`.
        """
        with record_function("_compute_slice_attention_sdpa"):
            # In this case we're using ShardTensor, ensure slice_token is *replicated*

            qkv = self.qkv_project(slice_tokens)

            qkv = rearrange(qkv, " b h s (t d) -> b h s t d", t=3, d=self.dim_head)

            # Use duck typing to check for ShardTensor to avoid circular import
            # (domain_parallel imports from nn, so nn cannot import from domain_parallel)
            if hasattr(qkv, "redistribute"):
                # This will be a differentiable allreduce
                qkv = qkv.redistribute(placements=[Replicate()])

            q_slice_token, k_slice_token, v_slice_token = qkv.unbind(3)

            # Apply scaled dot-product attention
            out_slice_token = torch.nn.functional.scaled_dot_product_attention(
                q_slice_token, k_slice_token, v_slice_token, is_causal=False
            )

            return out_slice_token

    def _project_attention_outputs(
        self,
        out_slice_token: Float[torch.Tensor, "B H S D"],
        slice_weights: Float[torch.Tensor, "B N H S"],
    ) -> Float[torch.Tensor, "B N C"]:
        r"""
        Project attended slice features back to token space.

        In distributed settings, ``out_slice_token`` is replicated while
        ``slice_weights`` may be sharded over tokens.

        Parameters
        ----------
        out_slice_token : torch.Tensor
            Attended slice features of shape :math:`(B, H, S, D)`.
        slice_weights : torch.Tensor
            Slice weights of shape :math:`(B, N, H, S)`.

        Returns
        -------
        torch.Tensor
            Output features of shape :math:`(B, N, C)` where :math:`C = H \cdot D`.
        """
        with record_function("_project_attention_outputs"):
            # Weighted combination: (B, N, H, S) @ (B, H, S, D) -> (B, N, H, D)
            out_x = torch.einsum("bths,bhsd->bthd", slice_weights, out_slice_token)

            # Concatenate heads: (B, N, H, D) -> (B, N, C) where C = H*D
            out_x = rearrange(out_x, "b t h d -> b t (h d)")

            # Output projection with dropout
            out_x = self.out_linear(out_x)
            return self.out_dropout(out_x)

    def forward(self, x: Float[torch.Tensor, "B N C"]) -> Float[torch.Tensor, "B N C"]:
        r"""
        Forward pass of physics attention.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape :math:`(B, N, C)`.

        Returns
        -------
        torch.Tensor
            Output tensor of shape :math:`(B, N, C)`.
        """
        # Input validation (skip during torch.compile)
        if not torch.compiler.is_compiling():
            if x.ndim != 3:
                raise ValueError(
                    f"Expected 3D input tensor (B, N, C), "
                    f"got {x.ndim}D tensor with shape {tuple(x.shape)}"
                )

            if x.shape[-1] != self.dim:
                raise ValueError(
                    f"Expected input feature dimension {self.dim}, got {x.shape[-1]}"
                )

        # Project inputs onto learned spaces
        projected = self.project_input_onto_slices(x)
        if self.plus:
            x_mid = projected
            fx_mid = x_mid  # Transolver++ reuses x_mid
        else:
            x_mid, fx_mid = projected  # type: ignore[misc]

        # Project onto slice space
        slice_projections = self.in_project_slice(x_mid)
        # slice_projections: (B, N, H, S)

        # Compute slice weights and aggregate features per slice
        slice_weights, slice_tokens = self._compute_slices_from_projections(
            slice_projections, fx_mid
        )
        # slice_weights: (B, N, H, S)
        # slice_tokens: (B, H, S, D)

        # Apply attention among slices
        if self.use_te:
            out_slice_token = self._compute_slice_attention_te(slice_tokens)
        else:
            out_slice_token = self._compute_slice_attention_sdpa(slice_tokens)
        # out_slice_token: (B, H, S, D)

        # Project back to token space
        outputs = self._project_attention_outputs(out_slice_token, slice_weights)
        # outputs: (B, N, C)

        return outputs

class PhysicsAttentionIrregularMesh(PhysicsAttentionBase):
    r"""
    Physics attention for irregular/unstructured mesh data.

    Uses linear projections to map input tokens to the slice space, suitable
    for meshes with arbitrary connectivity.

    Parameters
    ----------
    dim : int
        Input feature dimension.
    heads : int, optional, default=8
        Number of attention heads.
    dim_head : int, optional, default=64
        Dimension per attention head.
    dropout : float, optional, default=0.0
        Dropout rate.
    slice_num : int, optional, default=64
        Number of physics slices.
    use_te : bool, optional, default=True
        Whether to use transformer engine.
    plus : bool, optional, default=False
        Whether to use Transolver++ variant.

    Forward
    -------
    x : torch.Tensor
        Input tensor of shape :math:`(B, N, C)` where :math:`B` is batch size,
        :math:`N` is number of tokens, and :math:`C` is feature dimension.

    Outputs
    -------
    torch.Tensor
        Output tensor of shape :math:`(B, N, C)`.

    Examples
    --------
    >>> import torch
    >>> attn = PhysicsAttentionIrregularMesh(dim=128, heads=4, dim_head=32, dropout=0.0, slice_num=16, use_te=False)
    >>> x = torch.randn(2, 1000, 128)
    >>> out = attn(x)
    >>> out.shape
    torch.Size([2, 1000, 128])
    """

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        slice_num: int = 64,
        use_te: bool = True,
        plus: bool = False,
    ):
        super().__init__(dim, heads, dim_head, dropout, slice_num, use_te, plus)
        inner_dim = dim_head * heads

        # Linear projections for irregular mesh data
        if use_te:
            self.in_project_x = te.Linear(dim, inner_dim)
            if not plus:
                self.in_project_fx = te.Linear(dim, inner_dim)
        else:
            self.in_project_x = nn.Linear(dim, inner_dim)
            if not plus:
                self.in_project_fx = nn.Linear(dim, inner_dim)

    def project_input_onto_slices(
        self, x: Float[torch.Tensor, "B N C"]
    ) -> (
        Float[torch.Tensor, "B N H D"]
        | tuple[
            Float[torch.Tensor, "B N H D"],
            Float[torch.Tensor, "B N H D"],
        ]
    ):
        r"""
        Project input onto slice space using linear layers.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape :math:`(B, N, C)`.

        Returns
        -------
        torch.Tensor | tuple[torch.Tensor, torch.Tensor]
            Projected tensors of shape :math:`(B, N, H, D)` where :math:`H` is
            number of attention heads and :math:`D` is dimension per head.
        """
        fx = None if self.plus else self.in_project_fx
        return _project_input(
            x,
            self.in_project_x,
            self.heads,
            self.dim_head,
            "B N (H D) -> B N H D",
            project_fx=fx,
        )


class PhysicsAttentionStructuredMesh2D(PhysicsAttentionBase):
    r"""
    Physics attention for 2D structured/image-like data.

    Uses 2D convolutions to project inputs, leveraging spatial locality in
    structured grids.

    Parameters
    ----------
    dim : int
        Input feature dimension.
    spatial_shape : tuple[int, int]
        Spatial dimensions (height, width) of the input.
    heads : int, optional, default=8
        Number of attention heads.
    dim_head : int, optional, default=64
        Dimension per attention head.
    dropout : float, optional, default=0.0
        Dropout rate.
    slice_num : int, optional, default=64
        Number of physics slices.
    kernel : int, optional, default=3
        Convolution kernel size.
    use_te : bool, optional, default=True
        Whether to use transformer engine.
    plus : bool, optional, default=False
        Whether to use Transolver++ variant.

    Forward
    -------
    x : torch.Tensor
        Input tensor of shape :math:`(B, N, C)` where :math:`B` is batch size,
        :math:`N` is number of tokens (flattened spatial: height times width),
        and :math:`C` is feature dimension.

    Outputs
    -------
    torch.Tensor
        Output tensor of shape :math:`(B, N, C)`.

    Examples
    --------
    >>> import torch
    >>> attn = PhysicsAttentionStructuredMesh2D(
    ...     dim=128,
    ...     spatial_shape=(32, 32),
    ...     heads=4,
    ...     dim_head=32,
    ...     dropout=0.0,
    ...     slice_num=16,
    ...     use_te=False,
    ... )
    >>> x = torch.randn(2, 32*32, 128)
    >>> out = attn(x)
    >>> out.shape
    torch.Size([2, 1024, 128])
    """

    def __init__(
        self,
        dim: int,
        spatial_shape: tuple[int, int],
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        slice_num: int = 64,
        kernel: int = 3,
        use_te: bool = True,
        plus: bool = False,
    ):
        super().__init__(dim, heads, dim_head, dropout, slice_num, use_te, plus)

        inner_dim = dim_head * heads
        self.H = spatial_shape[0]
        self.W = spatial_shape[1]

        # 2D convolution projections
        self.in_project_x = nn.Conv2d(dim, inner_dim, kernel, 1, kernel // 2)
        if not plus:
            self.in_project_fx = nn.Conv2d(dim, inner_dim, kernel, 1, kernel // 2)

    def project_input_onto_slices(
        self, x: Float[torch.Tensor, "B N C"]
    ) -> (
        Float[torch.Tensor, "B N H D"]
        | tuple[
            Float[torch.Tensor, "B N H D"],
            Float[torch.Tensor, "B N H D"],
        ]
    ):
        r"""
        Project input onto slice space using 2D convolutions.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape :math:`(B, N, C)` where :math:`N` is the
            flattened spatial dimension (height times width).

        Returns
        -------
        torch.Tensor | tuple[torch.Tensor, torch.Tensor]
            Projected tensors of shape :math:`(B, N, H, D)` where :math:`H` is
            number of attention heads and :math:`D` is dimension per head.
        """
        B = x.shape[0]
        C = x.shape[-1]

        # Reshape from flattened to 2D spatial format: (B, N, C) -> (B, C, H_s, W_s)
        x = x.view(B, self.H, self.W, C)
        x = x.permute(0, 3, 1, 2)

        fx = None if self.plus else self.in_project_fx
        return _project_input(
            x,
            self.in_project_x,
            self.heads,
            self.dim_head,
            "B (H D) h w -> B (h w) H D",
            project_fx=fx,
        )


class PhysicsAttentionStructuredMesh3D(PhysicsAttentionBase):
    r"""
    Physics attention for 3D structured/volumetric data.

    Uses 3D convolutions to project inputs, suitable for voxel-based
    representations.

    Parameters
    ----------
    dim : int
        Input feature dimension.
    spatial_shape : tuple[int, int, int]
        Spatial dimensions (height, width, depth) of the input.
    heads : int, optional, default=8
        Number of attention heads.
    dim_head : int, optional, default=64
        Dimension per attention head.
    dropout : float, optional, default=0.0
        Dropout rate.
    slice_num : int, optional, default=32
        Number of physics slices.
    kernel : int, optional, default=3
        Convolution kernel size.
    use_te : bool, optional, default=True
        Whether to use transformer engine.
    plus : bool, optional, default=False
        Whether to use Transolver++ variant.

    Forward
    -------
    x : torch.Tensor
        Input tensor of shape :math:`(B, N, C)` where :math:`B` is batch size,
        :math:`N` is number of tokens (flattened spatial: height times width
        times depth), and :math:`C` is feature dimension.

    Outputs
    -------
    torch.Tensor
        Output tensor of shape :math:`(B, N, C)`.

    Examples
    --------
    >>> import torch
    >>> attn = PhysicsAttentionStructuredMesh3D(
    ...     dim=64,
    ...     spatial_shape=(16, 16, 16),
    ...     heads=4,
    ...     dim_head=16,
    ...     dropout=0.0,
    ...     slice_num=8,
    ...     use_te=False,
    ... )
    >>> x = torch.randn(2, 16*16*16, 64)
    >>> out = attn(x)
    >>> out.shape
    torch.Size([2, 4096, 64])
    """

    def __init__(
        self,
        dim: int,
        spatial_shape: tuple[int, int, int],
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        slice_num: int = 32,
        kernel: int = 3,
        use_te: bool = True,
        plus: bool = False,
    ):
        super().__init__(dim, heads, dim_head, dropout, slice_num, use_te, plus)

        inner_dim = dim_head * heads
        self.H = spatial_shape[0]
        self.W = spatial_shape[1]
        self.D = spatial_shape[2]

        # 3D convolution projections
        self.in_project_x = nn.Conv3d(dim, inner_dim, kernel, 1, kernel // 2)
        if not plus:
            self.in_project_fx = nn.Conv3d(dim, inner_dim, kernel, 1, kernel // 2)

    def project_input_onto_slices(
        self, x: Float[torch.Tensor, "B N C"]
    ) -> (
        Float[torch.Tensor, "B N H D"]
        | tuple[
            Float[torch.Tensor, "B N H D"],
            Float[torch.Tensor, "B N H D"],
        ]
    ):
        r"""
        Project input onto slice space using 3D convolutions.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape :math:`(B, N, C)` where :math:`N` is the
            flattened spatial dimension (height times width times depth).

        Returns
        -------
        torch.Tensor | tuple[torch.Tensor, torch.Tensor]
            Projected tensors of shape :math:`(B, N, H, D)` where :math:`H` is
            number of attention heads and :math:`D` is dimension per head.
        """
        B = x.shape[0]
        C = x.shape[-1]

        # Reshape from flattened to 3D spatial format: (B, N, C) -> (B, C, H_s, W_s, D_s)
        x = x.view(B, self.H, self.W, self.D, C)
        x = x.permute(0, 4, 1, 2, 3)

        fx = None if self.plus else self.in_project_fx
        return _project_input(
            x,
            self.in_project_x,
            self.heads,
            self.dim_head,
            "B (H D) h w d -> B (h w d) H D",
            project_fx=fx,
        )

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

ACTIVATION = {
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU(0.1),
    "softplus": nn.Softplus,
    "ELU": nn.ELU,
    "silu": nn.SiLU,
}


class _TransolverMlp(Mlp):
    """Mlp subclass with state dict compatibility for legacy Transolver checkpoints.

    This class provides backward compatibility for loading checkpoints saved with
    the old Transolver MLP class, which used different attribute names:
    - Old: `linear_pre`, `linear_post`, `linears`
    - New: `layers` (Sequential)

    The mapping handles the common case where `n_layers=0` (no hidden layers with
    residual connections), which was the typical usage pattern in Transolver.
    """

    # Mapping from old checkpoint keys to new Mlp keys
    # This assumes the typical usage: n_layers=0, which means just linear_pre -> act -> linear_post
    # Old structure: linear_pre (input->hidden), linear_post (hidden->output)
    # New structure: layers.0 (input->hidden), layers.1 (activation), layers.2 (hidden->output)
    _OLD_TO_NEW_KEYS = {
        "linear_pre.weight": "layers.0.weight",
        "linear_pre.bias": "layers.0.bias",
        "linear_post.weight": "layers.2.weight",
        "linear_post.bias": "layers.2.bias",
    }

    _NEW_TO_OLD_KEYS = {v: k for k, v in _OLD_TO_NEW_KEYS.items()}

    def _load_from_state_dict(
        self,
        state_dict: dict,
        prefix: str,
        local_metadata: dict,
        strict: bool,
        missing_keys: list,
        unexpected_keys: list,
        assign: bool = False,
    ):
        """Load state dict with automatic key remapping for legacy checkpoints.

        This hook is called by PyTorch for each module during load_state_dict().
        We intercept it to remap old-style keys (linear_pre, linear_post) to
        new-style keys (layers.0, layers.2) before the actual loading.
        """
        # Check for old-style keys with this module's prefix
        # e.g., prefix="preprocess." -> look for "preprocess.linear_pre.weight"
        for old_suffix, new_suffix in self._OLD_TO_NEW_KEYS.items():
            old_key = prefix + old_suffix
            new_key = prefix + new_suffix
            if old_key in state_dict and new_key not in state_dict:
                # Remap old key to new key
                state_dict[new_key] = state_dict.pop(old_key)

        return super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            assign,
        )


class TransolverBlock(nn.Module):
    r"""
    Transformer encoder block with physics attention mechanism.

    This block replaces standard attention with physics attention, which learns
    to project inputs onto physics-informed slices before applying attention.

    Parameters
    ----------
    num_heads : int
        Number of attention heads.
    hidden_dim : int
        Hidden dimension of the block.
    dropout : float
        Dropout rate.
    act : str, optional, default="gelu"
        Activation function name.
    mlp_ratio : int, optional, default=4
        Ratio of MLP hidden dimension to ``hidden_dim``.
    last_layer : bool, optional, default=False
        Whether this is the last layer (applies output projection).
    out_dim : int, optional, default=1
        Output dimension (only used if ``last_layer=True``).
    slice_num : int, optional, default=32
        Number of physics slices.
    spatial_shape : tuple[int, ...] | None, optional, default=None
        Spatial shape for structured data. ``None`` for irregular meshes.
    use_te : bool, optional, default=True
        Whether to use transformer engine.
    plus : bool, optional, default=False
        Whether to use Transolver++ variant.

    Forward
    -------
    fx : torch.Tensor
        Input tensor of shape :math:`(B, N, C)` where :math:`B` is batch size,
        :math:`N` is number of tokens, :math:`C` is hidden dimension.

    Outputs
    -------
    torch.Tensor
        Output tensor of shape :math:`(B, N, C)`, or :math:`(B, N, C_{out})`
        if ``last_layer=True``.
    """

    def __init__(
        self,
        num_heads: int,
        hidden_dim: int,
        dropout: float,
        act: str = "gelu",
        mlp_ratio: int = 4,
        last_layer: bool = False,
        out_dim: int = 1,
        slice_num: int = 32,
        spatial_shape: tuple[int, ...] | None = None,
        use_te: bool = True,
        plus: bool = False,
    ):
        super().__init__()

        if use_te and not TE_AVAILABLE:
            raise ImportError(
                "Transformer Engine is not installed. Please install it with "
                "`pip install transformer-engine`."
            )

        self.last_layer = last_layer

        # Layer normalization before attention
        if use_te:
            self.ln_1 = te.LayerNorm(hidden_dim)
        else:
            self.ln_1 = nn.LayerNorm(hidden_dim)

        # Select appropriate physics attention based on spatial structure
        if spatial_shape is None:
            self.Attn = PhysicsAttentionIrregularMesh(
                hidden_dim,
                heads=num_heads,
                dim_head=hidden_dim // num_heads,
                dropout=dropout,
                slice_num=slice_num,
                use_te=use_te,
                plus=plus,
            )
        else:
            if len(spatial_shape) == 2:
                self.Attn = PhysicsAttentionStructuredMesh2D(
                    hidden_dim,
                    spatial_shape=spatial_shape,
                    heads=num_heads,
                    dim_head=hidden_dim // num_heads,
                    dropout=dropout,
                    slice_num=slice_num,
                    use_te=use_te,
                    plus=plus,
                )
            elif len(spatial_shape) == 3:
                self.Attn = PhysicsAttentionStructuredMesh3D(
                    hidden_dim,
                    spatial_shape=spatial_shape,
                    heads=num_heads,
                    dim_head=hidden_dim // num_heads,
                    dropout=dropout,
                    slice_num=slice_num,
                    use_te=use_te,
                    plus=plus,
                )
            else:
                raise ValueError(
                    f"Unexpected length of spatial shape encountered in Transolver_block: "
                    f"{len(spatial_shape)}. Expected 2 or 3."
                )

        # Feed-forward network with layer norm
        if use_te:
            self.ln_mlp1 = te.LayerNormMLP(
                hidden_size=hidden_dim,
                ffn_hidden_size=hidden_dim * mlp_ratio,
            )
        else:
            self.ln_mlp1 = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                _TransolverMlp(
                    in_features=hidden_dim,
                    hidden_features=hidden_dim * mlp_ratio,
                    out_features=hidden_dim,
                    act_layer=act,
                    use_te=False,
                ),
            )

        # Output projection for final layer
        if self.last_layer:
            if use_te:
                self.ln_mlp2 = te.LayerNormLinear(
                    in_features=hidden_dim, out_features=out_dim
                )
            else:
                self.ln_mlp2 = nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, out_dim),
                )

    def forward(
        self, fx: Float[torch.Tensor, "B N C"]
    ) -> Float[torch.Tensor, "B N C_out"]:
        r"""
        Forward pass of the Transolver block.

        Parameters
        ----------
        fx : torch.Tensor
            Input tensor of shape :math:`(B, N, C)`.

        Returns
        -------
        torch.Tensor
            Output tensor of shape :math:`(B, N, C)`, or :math:`(B, N, C_{out})`
            if ``last_layer=True``.
        """
        # Apply physics attention with residual connection
        fx = self.Attn(self.ln_1(fx)) + fx

        # Apply feed-forward network with residual connection
        fx = self.ln_mlp1(fx) + fx

        # Apply output projection if last layer
        if self.last_layer:
            return self.ln_mlp2(fx)
        else:
            return fx

ACT2FN = {
    "relu": nn.ReLU,
    "leaky_relu": (nn.LeakyReLU, {"negative_slope": 0.1}),
    "prelu": nn.PReLU,
    "relu6": nn.ReLU6,
    "elu": nn.ELU,
    "celu": (nn.CELU, {"alpha": 1.0}),
    "selu": nn.SELU,
    "silu": nn.SiLU,
    "gelu": nn.GELU,
    "sigmoid": nn.Sigmoid,
    "logsigmoid": nn.LogSigmoid,
    "softplus": nn.Softplus,
    "softshrink": nn.Softshrink,
    "softsign": nn.Softsign,
    "tanh": nn.Tanh,
    "tanhshrink": nn.Tanhshrink,
    "threshold": (nn.Threshold, {"threshold": 1.0, "value": 1.0}),
    "hardtanh": nn.Hardtanh,
}


def get_activation(activation: str) -> nn.Module:
    """Returns an activation function given a string

    Parameters
    ----------
    activation : str
        String identifier for the desired activation function

    Returns
    -------
    Activation function

    Raises
    ------
    KeyError
        If the specified activation function is not found in the dictionary
    """
    try:
        activation = activation.lower()
        module = ACT2FN[activation]
        if isinstance(module, tuple):
            return module[0](**module[1])
        else:
            return module()
    except KeyError:
        raise KeyError(
            f"Activation function {activation} not found. Available options are: {list(ACT2FN.keys())}"
        )
