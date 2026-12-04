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

"""PointFeatureConvBlock

Implementation: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/physicsnemo/models/figconvnet/point_feature_conv.py#L552
Profile source: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/test/models/figconvnet/test_figconvunet.py#L91
Source-defined point-convolution residual block using its same-point branch. This profile is derived from the official FIGConvUNet 100-vertex fixture, not a separate official test of this block. Its two learned message passes and normalized residual come from the pinned block.
"""

from __future__ import annotations

import torch
from torch import nn
import enum
import math
from types import SimpleNamespace
from typing import List, Literal, Optional, Tuple, Union
from torch import Tensor
from torch.nn import functional as F

PROFILES = {'figconv-derived-100points': {'batch': 1, 'points': 100, 'channels': 3, 'out_channels': 4, 'radius': 1.7320508075688772}}
DEFAULT_PROFILE = 'figconv-derived-100points'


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
    generator.manual_seed(0)
    return [torch.randn(profile['batch'], profile['points'], 3, generator=generator),
            torch.randn(profile['batch'], profile['points'], profile['channels'], generator=generator)]


class PointFeatures:
    r"""Features defined on a set of 3D points.

    This class represents point cloud data with associated per-point features.
    The vertices define the 3D positions and features store the feature vectors
    at each point.

    Parameters
    ----------
    vertices : torch.Tensor
        3D coordinates of shape :math:`(B, N, 3)` where :math:`B` is batch size
        and :math:`N` is number of points.
    features : torch.Tensor
        Feature vectors of shape :math:`(B, N, C)` where :math:`C` is the
        number of feature channels.

    Attributes
    ----------
    vertices : torch.Tensor
        Point coordinates of shape :math:`(B, N, 3)`.
    features : torch.Tensor
        Point features of shape :math:`(B, N, C)`.
    batch_size : int
        Number of samples in the batch.
    num_points : int
        Number of points per sample.
    num_channels : int
        Number of feature channels.

    Examples
    --------
    >>> import torch
    >>> vertices = torch.randn(2, 1000, 3)  # 2 batches, 1000 points each
    >>> features = torch.randn(2, 1000, 64)  # 64 feature channels
    >>> pf = PointFeatures(vertices, features)
    >>> pf.batch_size
    2
    >>> pf.num_points
    1000

    Note
    ----
    The class supports arithmetic operations (``+``, ``*``) that operate on
    the features while preserving the vertices.
    """

    _shape_hint = None  # default value for type hint support
    vertices: Float[Tensor, "B N 3"]
    features: Float[Tensor, "B N C"]
    num_channels: int = None
    num_points: int = None

    def __class_getitem__(cls, item: str):
        """Support for parameterized type hints like PointFeatures["B N C"]."""

        # Create a new subclass with the shape hint set
        class _PointFeaturesSubclass(cls):
            _shape_hint = tuple(item.split())

        return _PointFeaturesSubclass

    def __init__(
        self,
        vertices: Float[Tensor, "batch num_points 3"],
        features: Float[Tensor, "batch num_points channels"],
    ) -> None:
        self.vertices = vertices
        self.features = features
        self.check()
        self.batch_size = len(self.vertices)
        self.num_points = self.vertices.shape[1]
        self.num_channels = self.features.shape[-1]

    @property
    def device(self) -> torch.device:
        """Return the device where tensors are stored."""
        return self.vertices.device

    def check(self) -> None:
        r"""Validate tensor shapes and consistency.

        Raises
        ------
        ValueError
            If tensor shapes are invalid or inconsistent.
        """
        if self.vertices.ndim != 3:
            raise ValueError(f"Expected 3D vertices tensor, got {self.vertices.ndim}D")
        if self.features.ndim != 3:
            raise ValueError(f"Expected 3D features tensor, got {self.features.ndim}D")
        if self.vertices.shape[0] != self.features.shape[0]:
            raise ValueError(
                f"Batch size mismatch: vertices {self.vertices.shape[0]} vs features {self.features.shape[0]}"
            )
        if self.vertices.shape[1] != self.features.shape[1]:
            raise ValueError(
                f"Number of points mismatch: vertices {self.vertices.shape[1]} vs features {self.features.shape[1]}"
            )
        if self.vertices.shape[2] != 3:
            raise ValueError(f"Expected 3D coordinates, got {self.vertices.shape[2]}D")

    def to(self, device: torch.device) -> "PointFeatures":
        r"""Move tensors to specified device.

        Parameters
        ----------
        device : torch.device
            Target device (e.g., 'cuda', 'cpu').

        Returns
        -------
        PointFeatures
            Self, with tensors moved to the target device.
        """
        self.vertices = self.vertices.to(device)
        self.features = self.features.to(device)
        return self

    def expand_batch_size(self, batch_size: int) -> "PointFeatures":
        r"""Expand tensors to a larger batch size.

        Parameters
        ----------
        batch_size : int
            Target batch size.

        Returns
        -------
        PointFeatures
            Self, with expanded batch dimension.
        """
        if batch_size == 1:
            return self

        # contiguous tensor is required for view operation
        self.vertices = self.vertices.expand(batch_size, -1, -1).contiguous()
        self.features = self.features.expand(batch_size, -1, -1).contiguous()
        self.batch_size = batch_size
        return self

    def voxel_down_sample(self, voxel_size: float) -> "PointFeatures":
        r"""Downsample points using voxel grid filtering.

        Groups points into voxel cells and keeps one point per cell.

        Parameters
        ----------
        voxel_size : float
            Size of the voxel grid cells.

        Returns
        -------
        PointFeatures
            Downsampled point features with reduced number of points.
        """
        down_vertices = []
        down_features = []

        # Process each batch element separately
        for vert, feat in zip(self.vertices, self.features):
            if len(vert.shape) != 2:
                raise ValueError(f"Expected 2D vertex tensor, got {len(vert.shape)}D")
            if vert.shape[1] != 3:
                raise ValueError(f"Expected 3D coordinates, got {vert.shape[1]}D")

            # Compute voxel indices for each point
            int_coords = torch.floor((vert) / voxel_size).int()

            # Get unique voxel indices
            voxels, groups = torch.unique(int_coords, sorted=True, return_inverse=True, dim=0)
            first = groups.new_full((len(voxels),), int_coords.size(0))
            unique_indices = first.scatter_reduce(0, groups, torch.arange(len(vert), device=vert.device), reduce="amin")

            down_vertices.append(vert[unique_indices])
            down_features.append(feat[unique_indices])

        # Clip to minimum length across batch for consistent tensor shape
        min_len = min([len(vert) for vert in down_vertices])
        down_vertices = torch.stack([vert[:min_len] for vert in down_vertices], dim=0)
        down_features = torch.stack([feat[:min_len] for feat in down_features], dim=0)

        return PointFeatures(down_vertices, down_features)

    def contiguous(self) -> "PointFeatures":
        r"""Make tensors contiguous in memory.

        Returns
        -------
        PointFeatures
            Self, with contiguous tensors.
        """
        self.vertices = self.vertices.contiguous()
        self.features = self.features.contiguous()
        return self

    def __add__(self, other: "PointFeatures") -> "PointFeatures":
        """Add features element-wise, preserving vertices."""
        if self.batch_size != other.batch_size:
            raise ValueError(
                f"Batch size mismatch: {self.batch_size} vs {other.batch_size}"
            )
        if self.num_channels != other.num_channels:
            raise ValueError(
                f"Channel mismatch: {self.num_channels} vs {other.num_channels}"
            )
        return PointFeatures(self.vertices, self.features + other.features)

    def __mul__(self, other: "PointFeatures") -> "PointFeatures":
        """Multiply features element-wise, preserving vertices."""
        if self.batch_size != other.batch_size:
            raise ValueError(
                f"Batch size mismatch: {self.batch_size} vs {other.batch_size}"
            )
        if self.num_channels != other.num_channels:
            raise ValueError(
                f"Channel mismatch: {self.num_channels} vs {other.num_channels}"
            )
        return PointFeatures(self.vertices, self.features * other.features)

    def __len__(self) -> int:
        """Return the batch size."""
        return self.batch_size

    def __repr__(self) -> str:
        """Return string representation."""
        return f"PointFeatures(vertices={self.vertices.shape}, features={self.features.shape})"

class SinusoidalEncoding(nn.Module):
    r"""Sinusoidal positional encoding using Fourier features.

    This module transforms input coordinates into a higher-dimensional space
    using sine and cosine functions at multiple frequencies. This encoding
    helps neural networks learn high-frequency patterns from low-dimensional
    spatial inputs.

    The encoding for a scalar input :math:`x` is computed as:

    .. math::

        \text{enc}(x) = [\cos(2\pi f_1 x), \sin(2\pi f_1 x), ...,
                         \cos(2\pi f_n x), \sin(2\pi f_n x)]

    where :math:`f_i = 2^i / \text{data\_range}` are the frequencies.

    Parameters
    ----------
    num_channels : int
        Total number of output channels. Must be even since each frequency
        contributes both sine and cosine components.
    data_range : float, optional, default=2.0
        Range of input data, used to normalize frequencies.

    Attributes
    ----------
    num_channels : int
        Number of output channels.
    data_range : float
        Data range for frequency normalization.

    Forward
    -------
    x : torch.Tensor
        Input tensor of any shape. The encoding is applied to the last
        dimension and expands it by ``num_channels``.

    Outputs
    -------
    torch.Tensor
        Encoded tensor with shape ``(*x.shape, num_channels)`` flattened
        over the last two dimensions.

    Examples
    --------
    >>> import torch
    >>> encoder = SinusoidalEncoding(num_channels=32, data_range=2.0)
    >>> x = torch.randn(4, 100, 3)  # (batch, points, xyz)
    >>> encoded = encoder(x)
    >>> encoded.shape
    torch.Size([4, 100, 96])

    Note
    ----
    The encoding is applied independently to each element along the last
    dimension of the input. For 3D coordinates, this results in
    ``3 * num_channels`` output features.

    See Also
    --------
    :class:`~physicsnemo.models.figconvnet.components.mlp.MLP`
    """

    def __init__(self, num_channels: int, data_range: float = 2.0):
        super().__init__()
        if num_channels % 2 != 0:
            raise ValueError(
                f"num_channels must be even for sin/cos, got {num_channels}"
            )
        self.num_channels = num_channels
        self.data_range = data_range

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""Apply sinusoidal encoding to input tensor.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of arbitrary shape. Encoding is applied to the
            last dimension.

        Returns
        -------
        torch.Tensor
            Encoded tensor with expanded last dimension.
        """
        # Compute frequencies: 2^0, 2^1, ..., 2^(num_channels/2 - 1)
        freqs = 2 ** torch.arange(
            start=0, end=self.num_channels // 2, device=x.device
        ).to(x.dtype)

        # Scale frequencies by 2*pi / data_range
        freqs = (2 * math.pi / self.data_range) * freqs

        # Expand x to broadcast with frequencies
        x = x.unsqueeze(-1)  # (..., D, 1)

        # Broadcast freqs to match x dimensions
        freqs = freqs.reshape((1,) * (len(x.shape) - 1) + freqs.shape)

        # Compute sinusoidal encoding
        x = x * freqs  # (..., D, num_channels // 2)

        # Concatenate cos and sin, then flatten last two dimensions
        x = torch.cat([x.cos(), x.sin()], dim=-1).flatten(start_dim=-2)

        return x

class MLPBlock(nn.Module):
    r"""Two-layer MLP block with residual connection.

    A compact MLP block consisting of:
    1. Linear projection to hidden dimension
    2. Layer normalization and activation
    3. Linear projection to output dimension
    4. Layer normalization
    5. Residual connection from input
    6. Final activation

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    hidden_channels : int, optional, default=None
        Number of hidden channels. Defaults to ``in_channels``.
    out_channels : int, optional, default=None
        Number of output channels. Defaults to ``in_channels``.
    activation : type[nn.Module], optional, default=nn.GELU
        Activation function class.

    Attributes
    ----------
    in_channels : int
        Number of input channels.

    Forward
    -------
    x : torch.Tensor
        Input tensor of shape :math:`(..., C_{in})`.

    Outputs
    -------
    torch.Tensor
        Output tensor of shape :math:`(..., C_{out})`.

    Examples
    --------
    >>> import torch
    >>> block = MLPBlock(in_channels=64, hidden_channels=128, out_channels=64)
    >>> x = torch.randn(4, 100, 64)
    >>> out = block(x)
    >>> out.shape
    torch.Size([4, 100, 64])

    Note
    ----
    This block always includes a residual connection. When input and output
    dimensions differ, a linear projection is applied to the shortcut.

    See Also
    --------
    :class:`ResidualLinearBlock`
    :class:`MLP`
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = None,
        out_channels: int = None,
        activation: type[nn.Module] = nn.GELU,
    ):
        super().__init__()

        # Default hidden and output channels to input channels
        if hidden_channels is None:
            hidden_channels = in_channels
        if out_channels is None:
            out_channels = in_channels

        self.in_channels = in_channels

        # First layer: project to hidden dimension
        self.fc1 = nn.Linear(in_channels, hidden_channels)
        self.norm1 = nn.LayerNorm(hidden_channels)

        # Second layer: project to output dimension
        self.fc2 = nn.Linear(hidden_channels, out_channels)
        self.norm2 = nn.LayerNorm(out_channels)

        # Shortcut: project input to output dimension if needed
        self.shortcut = nn.Linear(in_channels, out_channels)

        self.activation = activation()

    def forward(self, x: Float[Tensor, "... C1"]) -> Float[Tensor, "... C2"]:
        r"""Apply MLPBlock transformation.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape :math:`(..., C_{in})`.

        Returns
        -------
        torch.Tensor
            Output tensor of shape :math:`(..., C_{out})`.
        """
        # Main path: fc1 -> norm1 -> activation -> fc2 -> norm2
        out = self.activation(self.norm1(self.fc1(x)))
        out = self.norm2(self.fc2(out))

        # Add skip connection and apply final activation
        out = self.activation(out + self.shortcut(x))

        return out


@torch.no_grad()
def batched_neighbor_radius_search(in_vertices, out_vertices, radius, search_method=None):
    indices, counts = [], []
    source_count = in_vertices.size(1)
    for batch, (source, queries) in enumerate(zip(in_vertices, out_vertices)):
        for group in queries.split(1024):
            distance2 = (group[:, None, :] - source[None, :, :]).square().sum(dim=-1)
            mask = distance2 <= radius ** 2
            indices.append(torch.where(mask)[1] + batch * source_count)
            counts.append(mask.sum(dim=1))
    neighbors = torch.cat(indices)
    sizes = torch.cat(counts)
    return SimpleNamespace(neighbors_index=neighbors, neighbors_row_splits=F.pad(sizes.cumsum(0), (1, 0)))


@torch.no_grad()
def batched_neighbor_knn_search(in_vertices, out_vertices, k):
    distance = torch.cdist(out_vertices, in_vertices)
    return distance.topk(k, largest=False).indices + in_vertices.size(1) * torch.arange(in_vertices.size(0), device=in_vertices.device)[:, None, None]


def row_reduction(features, neighbors_row_splits, reduction):
    counts = neighbors_row_splits.diff()
    members = torch.arange(counts.numel(), device=features.device).repeat_interleave(counts)
    empty = features.new_zeros((counts.numel(), features.size(-1)))
    if reduction in ('max', 'min'):
        indices = members[:, None].expand_as(features)
        reduce = 'amax' if reduction == 'max' else 'amin'
        return empty.scatter_reduce(0, indices, features, reduce=reduce, include_self=False)
    total = empty.index_add(0, members, features)
    if reduction == 'sum':
        return total
    divisor = counts.clamp_min(1)[:, None]
    mean = total / divisor
    if reduction == 'mean':
        return mean
    if reduction in ('var', 'std'):
        variance = empty.index_add(0, members, features.square()) / divisor - mean.square()
        return variance if reduction == 'var' else (variance + 1e-6).sqrt()
    raise ValueError(f'unsupported reduction {reduction!r}')


class PointFeatureTransform(nn.Module):
    r"""Apply a transform to point feature tensors.

    Wraps an arbitrary transform (e.g., MLP, normalization) to operate on
    the feature tensors within PointFeatures objects while preserving vertices.

    Parameters
    ----------
    feature_transform : nn.Module
        Transform module to apply to the feature tensor.

    Forward
    -------
    point_features : PointFeatures
        Input point features.

    Outputs
    -------
    PointFeatures
        Transformed point features with same vertices.

    Examples
    --------
    >>> import torch
    >>> import torch.nn as nn
    >>> transform = PointFeatureTransform(nn.Linear(64, 128))
    """

    def __init__(
        self,
        feature_transform: nn.Module,
    ):
        super().__init__()
        self.feature_transform = feature_transform

    def forward(self, point_features: PointFeatures) -> PointFeatures:
        r"""Apply transform to point features.

        Parameters
        ----------
        point_features : PointFeatures
            Input point features.

        Returns
        -------
        PointFeatures
            Transformed point features.
        """
        return PointFeatures(
            point_features.vertices, self.feature_transform(point_features.features)
        )

class PointFeatureMLP(PointFeatureTransform):
    r"""MLP for point feature transformation.

    A simple two-layer MLP applied to point features.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    hidden_channels : int, optional, default=None
        Number of hidden channels. Defaults to ``multiplier * out_channels``.
    multiplier : int, optional, default=2
        Multiplier for computing default hidden channels.
    nonlinearity : nn.Module, optional, default=nn.GELU
        Activation function class.

    Forward
    -------
    point_features : PointFeatures
        Input point features with shape :math:`(B, N, C_{in})`.

    Outputs
    -------
    PointFeatures
        Transformed point features with shape :math:`(B, N, C_{out})`.

    Examples
    --------
    >>> import torch
    >>> mlp = PointFeatureMLP(64, 128)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: Optional[int] = None,
        multiplier: int = 2,
        nonlinearity: nn.Module = nn.GELU,
    ):
        if hidden_channels is None:
            hidden_channels = multiplier * out_channels
        PointFeatureTransform.__init__(
            self,
            nn.Sequential(
                nn.Linear(in_channels, hidden_channels),
                nonlinearity(),
                nn.Linear(hidden_channels, out_channels),
            ),
        )

class PointFeatureConv(nn.Module):
    r"""Point-based graph convolution.

    This module performs convolution on point clouds by aggregating features
    from neighboring points. It supports both radius-based and KNN neighbor
    search, with configurable edge features and reduction operations.

    The convolution operates as follows:

    1. Find neighbors for each output point (via radius or KNN search)
    2. Compute edge features from input and output point features
    3. Optionally add relative position information
    4. Transform edge features through an MLP
    5. Aggregate using specified reduction operations
    6. Transform aggregated features through output MLP

    Parameters
    ----------
    radius : float
        Search radius for neighbor finding (used when ``neighbor_search_type="radius"``).
    edge_transform_mlp : nn.Module, optional, default=None
        MLP for transforming edge features. Auto-created if None.
    out_transform_mlp : nn.Module, optional, default=None
        MLP for transforming aggregated features. Auto-created if None.
    in_channels : int, optional, default=8
        Number of input feature channels.
    out_channels : int, optional, default=32
        Number of output feature channels.
    hidden_dim : int, optional, default=None
        Hidden dimension for MLPs. Defaults to ``channel_multiplier * out_channels``.
    channel_multiplier : int, optional, default=2
        Multiplier for computing default hidden dimension.
    use_rel_pos : bool, optional, default=True
        Whether to include relative position in edge features.
    use_rel_pos_encode : bool, optional, default=False
        Whether to use sinusoidal encoding for relative positions.
    pos_encode_dim : int, optional, default=32
        Dimension of positional encoding.
    pos_encode_range : float, optional, default=4
        Range for positional encoding.
    reductions : List[REDUCTION_TYPES], optional, default=["mean"]
        Reduction operations for aggregating neighbor features.
    downsample_voxel_size : float, optional, default=None
        Voxel size for downsampling output points.
    out_point_feature_type : Literal["provided", "downsample", "same"], optional, default="same"
        How to determine output point locations.
    provided_in_channels : int, optional, default=None
        Input channels for provided output points.
    neighbor_search_vertices_scaler : torch.Tensor, optional, default=None
        Scaling factors for anisotropic neighbor search.
    neighbor_search_type : Literal["radius", "knn"], optional, default="radius"
        Type of neighbor search.
    radius_search_method : Literal["open3d", "warp"], optional, default="warp"
        Backend for radius search.
    knn_k : int, optional, default=None
        Number of neighbors for KNN search.

    Forward
    -------
    in_point_features : PointFeatures
        Input point features of shape :math:`(B, N, C_{in})`.
    out_point_features : PointFeatures, optional
        Output point features defining query locations (for "provided" type).
    neighbor_search_vertices_scaler : torch.Tensor, optional
        Per-call override for vertex scaling.

    Outputs
    -------
    PointFeatures
        Output point features of shape :math:`(B, M, C_{out})`.

    Note
    ----
    This is the core convolution operation for point-based neural networks,
    implementing a message-passing scheme on point clouds.

    See Also
    --------
    :class:`PointFeatureConvBlock`
    :func:`~physicsnemo.models.figconvnet.neighbor_ops.batched_neighbor_radius_search`
    """

    def __init__(
        self,
        radius: float,
        edge_transform_mlp: Optional[nn.Module] = None,
        out_transform_mlp: Optional[nn.Module] = None,
        in_channels: int = 8,
        out_channels: int = 32,
        hidden_dim: Optional[int] = None,
        channel_multiplier: int = 2,
        use_rel_pos: bool = True,
        use_rel_pos_encode: bool = False,
        pos_encode_dim: int = 32,
        pos_encode_range: float = 4,
        reductions: List[REDUCTION_TYPES] = ["mean"],
        downsample_voxel_size: Optional[float] = None,
        out_point_feature_type: Literal["provided", "downsample", "same"] = "same",
        provided_in_channels: Optional[int] = None,
        neighbor_search_vertices_scaler: Optional[Float[Tensor, "3"]] = None,
        neighbor_search_type: Literal["radius", "knn"] = "radius",
        radius_search_method: Literal["open3d", "warp"] = "warp",
        knn_k: Optional[int] = None,
    ):
        """If use_relative_position_encoding is True, the positional encoding vertex coordinate
        difference is added to the edge features.

        downsample_voxel_size: If not None, the input point cloud will be downsampled.

        out_point_feature_type: If "upsample", the output point features will be upsampled to the input point cloud size.

        use_rel_pos: If True, the relative position of the neighbor points will be used as the edge features.
        use_rel_pos_encode: If True, the encoding relative position of the neighbor points will be used as the edge features.

        if neighbor_search_vertices_scaler is not None, find neighbors using the
        scaled vertices. This allows finding neighbors with an axis aligned
        ellipsoidal neighborhood.
        """
        super().__init__()
        if not isinstance(reductions, (tuple, list)) or len(reductions) == 0:
            raise ValueError(
                f"reductions must be a list or tuple of length > 0, got {reductions}"
            )
        if out_point_feature_type == "provided":
            if downsample_voxel_size is not None:
                raise ValueError("downsample_voxel_size is only used for downsample")
            if provided_in_channels is None:
                raise ValueError(
                    "provided_in_channels must be provided for provided type"
                )
        elif out_point_feature_type == "downsample":
            if downsample_voxel_size is None:
                raise ValueError(
                    "downsample_voxel_size must be provided for downsample"
                )
            if provided_in_channels is not None:
                raise ValueError(
                    "provided_in_channels must be None for downsample type"
                )
        elif out_point_feature_type == "same":
            if downsample_voxel_size is not None:
                raise ValueError("downsample_voxel_size is only used for downsample")
            if provided_in_channels is not None:
                raise ValueError("provided_in_channels must be None for same type")
        if downsample_voxel_size is not None and downsample_voxel_size > radius:
            raise ValueError(
                f"downsample_voxel_size {downsample_voxel_size} must be <= radius {radius}"
            )
        self.reductions = reductions
        self.downsample_voxel_size = downsample_voxel_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_rel_pos = use_rel_pos
        self.use_rel_pos_encode = use_rel_pos_encode
        self.out_point_feature_type = out_point_feature_type
        self.neighbor_search_vertices_scaler = neighbor_search_vertices_scaler
        self.neighbor_search_type = neighbor_search_type
        self.radius_search_method = radius_search_method
        if neighbor_search_type == "radius":
            self.radius_or_k = radius
        elif neighbor_search_type == "knn":
            if knn_k is None:
                raise ValueError("knn_k must be provided for knn neighbor search type")
            self.radius_or_k = knn_k
        else:
            raise ValueError(
                f"neighbor_search_type must be radius or knn, got {neighbor_search_type}"
            )
        self.positional_encoding = SinusoidalEncoding(
            pos_encode_dim, data_range=pos_encode_range
        )
        # When down voxel size is not None, there will be out_point_features will be provided as an additional input
        if provided_in_channels is None:
            provided_in_channels = in_channels
        if hidden_dim is None:
            hidden_dim = channel_multiplier * out_channels
        if edge_transform_mlp is None:
            edge_in_channels = in_channels + provided_in_channels
            if use_rel_pos_encode:
                edge_in_channels += pos_encode_dim * 3
            elif use_rel_pos:
                edge_in_channels += 3
            edge_transform_mlp = MLPBlock(
                in_channels=edge_in_channels,
                hidden_channels=hidden_dim,
                out_channels=out_channels,
            )
        self.edge_transform_mlp = edge_transform_mlp
        if out_transform_mlp is None:
            out_transform_mlp = MLPBlock(
                in_channels=out_channels * len(reductions),
                hidden_channels=hidden_dim,
                out_channels=out_channels,
            )
        self.out_transform_mlp = out_transform_mlp

    def __repr__(self):
        out_str = f"{self.__class__.__name__}(in_channels={self.in_channels} out_channels={self.out_channels} search_type={self.neighbor_search_type} reductions={self.reductions}"
        if self.downsample_voxel_size is not None:
            out_str += f" down_voxel_size={self.downsample_voxel_size}"
        if self.use_rel_pos_encode:
            out_str += f" rel_pos_encode={self.use_rel_pos_encode}"
        out_str += ")"
        return out_str

    def forward(
        self,
        in_point_features: PointFeatures,
        out_point_features: Optional[PointFeatures] = None,
        neighbor_search_vertices_scaler: Optional[Float[Tensor, "3"]] = None,
    ) -> PointFeatures:
        r"""Apply point convolution.

        Parameters
        ----------
        in_point_features : PointFeatures
            Input point features of shape :math:`(B, N, C_{in})`.
        out_point_features : PointFeatures, optional
            Output point locations. Required for "provided" type, ignored otherwise.
        neighbor_search_vertices_scaler : torch.Tensor, optional
            Scaling factors for anisotropic neighbor search.

        Returns
        -------
        PointFeatures
            Output point features of shape :math:`(B, M, C_{out})`.
        """
        if self.out_point_feature_type == "provided":
            if out_point_features is None:
                raise ValueError(
                    "out_point_features must be provided for the provided type"
                )
        elif self.out_point_feature_type == "downsample":
            if out_point_features is not None:
                raise ValueError("out_point_features must be None for downsample type")
            out_point_features = in_point_features.voxel_down_sample(
                self.downsample_voxel_size
            )
        elif self.out_point_feature_type == "same":
            if out_point_features is not None:
                raise ValueError("out_point_features must be None for same type")
            out_point_features = in_point_features

        in_num_channels = in_point_features.num_channels
        out_num_channels = out_point_features.num_channels
        expected_edge_channels = (
            in_num_channels
            + out_num_channels
            + self.use_rel_pos_encode * self.positional_encoding.num_channels * 3
            + (not self.use_rel_pos_encode) * self.use_rel_pos * 3
        )
        if expected_edge_channels != self.edge_transform_mlp.in_channels:
            raise ValueError(
                f"input features shape {in_point_features.features.shape} and {out_point_features.features.shape} "
                f"does not match the edge_transform_mlp input features {self.edge_transform_mlp.in_channels}"
            )
        # Get the neighbors
        in_vertices = in_point_features.vertices
        out_vertices = out_point_features.vertices
        if self.neighbor_search_vertices_scaler is not None:
            neighbor_search_vertices_scaler = self.neighbor_search_vertices_scaler
        if neighbor_search_vertices_scaler is not None:
            in_vertices = in_vertices * neighbor_search_vertices_scaler.to(in_vertices)
            out_vertices = out_vertices * neighbor_search_vertices_scaler.to(
                out_vertices
            )

        if self.neighbor_search_type == "knn":
            device = in_vertices.device
            neighbors_index = batched_neighbor_knn_search(
                in_vertices, out_vertices, self.radius_or_k
            )
            # B x M x K index
            neighbors_index = neighbors_index.long().to(device).view(-1)
            # M row splits
            neighbors_row_splits = (
                torch.arange(
                    0, out_vertices.shape[0] * out_vertices.shape[1] + 1, device=device
                )
                * self.radius_or_k
            )
            rep_in_features = in_point_features.features.view(-1, in_num_channels)[
                neighbors_index
            ]
            num_reps = self.radius_or_k
        elif self.neighbor_search_type == "radius":
            neighbors = batched_neighbor_radius_search(
                in_vertices,
                out_vertices,
                radius=self.radius_or_k,
                search_method=self.radius_search_method,
            )
            neighbors_index = neighbors.neighbors_index.long()
            rep_in_features = in_point_features.features.view(-1, in_num_channels)[
                neighbors_index
            ]
            neighbors_row_splits = neighbors.neighbors_row_splits
            num_reps = neighbors_row_splits[1:] - neighbors_row_splits[:-1]
        else:
            raise ValueError(
                f"neighbor_search_type must be radius or knn, got {self.neighbor_search_type}"
            )
        # repeat the self features using num_reps
        self_features = torch.repeat_interleave(
            out_point_features.features.view(-1, out_num_channels).contiguous(),
            num_reps,
            dim=0,
        )
        edge_features = [rep_in_features, self_features]
        if self.use_rel_pos or self.use_rel_pos_encode:
            in_rep_vertices = in_point_features.vertices.view(-1, 3)[neighbors_index]
            self_vertices = torch.repeat_interleave(
                out_point_features.vertices.view(-1, 3).contiguous(), num_reps, dim=0
            )
            if self.use_rel_pos_encode:
                edge_features.append(
                    self.positional_encoding(
                        in_rep_vertices.view(-1, 3) - self_vertices.view(-1, 3)
                    )
                )
            elif self.use_rel_pos:
                edge_features.append(in_rep_vertices - self_vertices)
        edge_features = torch.cat(edge_features, dim=1)
        edge_features = self.edge_transform_mlp(edge_features)
        # if in_weight is not None:
        #     assert in_weight.shape[0] == in_point_features.features.shape[0]
        #     rep_weights = in_weight[neighbors_index]
        #     edge_features = edge_features * rep_weights.squeeze().unsqueeze(-1)

        out_features = [
            row_reduction(edge_features, neighbors_row_splits, reduction=reduction)
            for reduction in self.reductions
        ]
        out_features = torch.cat(out_features, dim=-1)
        out_features = self.out_transform_mlp(out_features)
        # Convert back to the original shape
        out_features = out_features.view(
            out_point_features.batch_size,
            out_point_features.num_points,
            out_features.shape[-1],
        )
        return PointFeatures(out_point_features.vertices, out_features)

class PointFeatureConvBlock(nn.Module):
    r"""Residual block with two point convolutions.

    A standard residual block architecture for point features consisting of:

    1. First point convolution (with optional downsampling)
    2. Normalization and activation
    3. Second point convolution (same resolution)
    4. Normalization
    5. Skip connection
    6. Final activation

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    radius : float
        Search radius for neighbor finding.
    use_rel_pos : bool, optional, default=True
        Whether to use relative positions.
    use_rel_pos_encode : bool, optional, default=False
        Whether to use sinusoidal positional encoding.
    pos_encode_dim : int, optional, default=32
        Dimension of positional encoding.
    reductions : List[REDUCTION_TYPES], optional, default=["mean"]
        Reduction operations for aggregation.
    downsample_voxel_size : float, optional, default=None
        Voxel size for downsampling.
    pos_encode_range : float, optional, default=4
        Range for positional encoding.
    out_point_feature_type : Literal["provided", "downsample", "same"], optional, default="same"
        How to determine output point locations.
    provided_in_channels : int, optional, default=None
        Input channels for provided output points.
    neighbor_search_type : Literal["radius", "knn"], optional, default="radius"
        Type of neighbor search.
    knn_k : int, optional, default=None
        Number of neighbors for KNN search.

    Forward
    -------
    in_point_features : PointFeatures
        Input point features of shape :math:`(B, N, C_{in})`.
    out_point_features : PointFeatures, optional
        Output point features (for "provided" type).

    Outputs
    -------
    PointFeatures
        Output point features of shape :math:`(B, M, C_{out})`.

    Note
    ----
    The skip connection is automatically adjusted based on the output type
    and channel dimensions.

    See Also
    --------
    :class:`PointFeatureConv`
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        radius: float,
        use_rel_pos: bool = True,
        use_rel_pos_encode: bool = False,
        pos_encode_dim: int = 32,
        reductions: List[REDUCTION_TYPES] = ["mean"],
        downsample_voxel_size: Optional[float] = None,
        pos_encode_range: float = 4,
        out_point_feature_type: Literal["provided", "downsample", "same"] = "same",
        provided_in_channels: Optional[int] = None,
        neighbor_search_type: Literal["radius", "knn"] = "radius",
        knn_k: Optional[int] = None,
    ):
        super().__init__()
        self.downsample_voxel_size = downsample_voxel_size
        self.out_point_feature_type = out_point_feature_type
        self.conv1 = PointFeatureConv(
            in_channels=in_channels,
            out_channels=out_channels,
            radius=radius,
            use_rel_pos=use_rel_pos,
            use_rel_pos_encode=use_rel_pos_encode,
            pos_encode_dim=pos_encode_dim,
            reductions=reductions,
            downsample_voxel_size=downsample_voxel_size,
            pos_encode_range=pos_encode_range,
            out_point_feature_type=out_point_feature_type,
            provided_in_channels=provided_in_channels,
            neighbor_search_type=neighbor_search_type,
            knn_k=knn_k,
        )
        self.conv2 = PointFeatureConv(
            in_channels=out_channels,
            out_channels=out_channels,
            radius=radius,
            use_rel_pos=use_rel_pos,
            pos_encode_range=pos_encode_range,
            reductions=reductions,
            out_point_feature_type="same",
            neighbor_search_type=neighbor_search_type,
            knn_k=knn_k,
        )
        self.norm1 = PointFeatureTransform(nn.LayerNorm(out_channels))
        self.norm2 = PointFeatureTransform(nn.LayerNorm(out_channels))
        if out_point_feature_type == "provided":
            self.shortcut = PointFeatureMLP(
                in_channels=provided_in_channels, out_channels=out_channels
            )
        elif in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = PointFeatureMLP(in_channels, out_channels)
        # if down_sample_voxel_size is None, just use MLP for shortcut, otherwise, use conv to downsample
        self.nonlinear = PointFeatureTransform(nn.GELU())

    def forward(
        self,
        in_point_features: PointFeatures,
        out_point_features: Optional[PointFeatures] = None,
    ) -> PointFeatures:
        r"""Apply residual block to point features.

        Parameters
        ----------
        in_point_features : PointFeatures
            Input point features.
        out_point_features : PointFeatures, optional
            Output point locations for "provided" type.

        Returns
        -------
        PointFeatures
            Processed point features.
        """
        if self.out_point_feature_type == "provided":
            if out_point_features is None:
                raise ValueError(
                    "out_point_features must be provided for the provided type"
                )
            out = self.conv1(in_point_features, out_point_features)
        elif self.out_point_feature_type == "downsample":
            if out_point_features is not None:
                raise ValueError("out_point_features must be None for downsample type")
            out_point_features = in_point_features.voxel_down_sample(
                self.downsample_voxel_size
            )
            out = self.conv1(in_point_features)
        elif self.out_point_feature_type == "same":
            if out_point_features is not None:
                raise ValueError("out_point_features must be None for same type")
            out_point_features = in_point_features
            out = self.conv1(in_point_features)
        out = self.nonlinear(self.norm1(out))
        out = self.norm2(self.conv2(out))
        return self.nonlinear(out + self.shortcut(out_point_features))


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        p = self.profile
        self.block = PointFeatureConvBlock(p['channels'],p['out_channels'],p['radius'],use_rel_pos_encode=True)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        vertices, features = inputs
        return self.block(PointFeatures(vertices,features)).features
