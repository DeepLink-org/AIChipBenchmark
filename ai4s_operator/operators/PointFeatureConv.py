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

"""PointFeatureConv

Implementation: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/physicsnemo/models/figconvnet/point_feature_conv.py#L208
Profile source: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/test/models/figconvnet/test_figconvunet.py#L91
The PointFeatureConv inside the default FIGConvUNet PointFeatureToGrid stage. Uses the official 100-vertex fixture shape and default first factorized grid, relative position encoding, radius and mean reduction. Synthetic features use the upstream width at this operator boundary.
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

PROFILES = {'official-100-to-xplane': {'batch': 1, 'points': 100, 'shape': (2, 128, 128), 'channels': 3, 'out_channels': 3}}
DEFAULT_PROFILE = 'official-100-to-xplane'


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

def grid_init(
    bb_max: Tuple[float, float, float],
    bb_min: Tuple[float, float, float],
    resolution: Tuple[int, int, int],
) -> Tensor:
    r"""Initialize a regular 3D grid of points within a bounding box.

    Creates a meshgrid of 3D coordinates spanning from ``bb_min`` to ``bb_max``
    with the specified resolution.

    Parameters
    ----------
    bb_max : Tuple[float, float, float]
        Maximum coordinates (x, y, z) of the bounding box.
    bb_min : Tuple[float, float, float]
        Minimum coordinates (x, y, z) of the bounding box.
    resolution : Tuple[int, int, int]
        Number of grid points along each axis (nx, ny, nz).

    Returns
    -------
    torch.Tensor
        Grid coordinates of shape :math:`(n_x, n_y, n_z, 3)` where the last
        dimension contains (x, y, z) coordinates.

    Examples
    --------
    >>> grid = grid_init((1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (10, 10, 10))
    >>> grid.shape
    torch.Size([10, 10, 10, 3])
    """
    # Define grid points using meshgrid
    grid = torch.meshgrid(
        torch.linspace(bb_min[0], bb_max[0], resolution[0]),
        torch.linspace(bb_min[1], bb_max[1], resolution[1]),
        torch.linspace(bb_min[2], bb_max[2], resolution[2]),
        indexing="ij",
    )
    grid = torch.stack(grid, dim=-1)  # (n_x, n_y, n_z, 3)
    return grid

class GridFeaturesMemoryFormat(str, enum.Enum):
    r"""Memory format for GridFeatures storage.

    This enum defines different memory layouts for storing 3D grid features.
    The factorized formats compress one spatial dimension into the channel
    dimension, enabling efficient 2D convolution operations.

    This class inherits from both ``str`` and ``enum.Enum`` to enable JSON
    serialization. Enum values can be directly serialized with ``json.dumps()``
    and deserialized using ``GridFeaturesMemoryFormat(value)``.

    Attributes
    ----------
    b_x_y_z_c : str
        Standard 3D format: Batch, X, Y, Z, Channels. Shape: :math:`(B, X, Y, Z, C)`
    b_c_x_y_z : str
        PyTorch 3D conv format: Batch, Channels, X, Y, Z. Shape: :math:`(B, C, X, Y, Z)`
    b_zc_x_y : str
        Factorized format with Z compressed: Batch, Z*Channels, X, Y.
        Shape: :math:`(B, Z \cdot C, X, Y)`
    b_xc_y_z : str
        Factorized format with X compressed: Batch, X*Channels, Y, Z.
        Shape: :math:`(B, X \cdot C, Y, Z)`
    b_yc_x_z : str
        Factorized format with Y compressed: Batch, Y*Channels, X, Z.
        Shape: :math:`(B, Y \cdot C, X, Z)`

    Note
    ----
    The factorized formats (``b_zc_x_y``, ``b_xc_y_z``, ``b_yc_x_z``) are key to
    the FIGConvNet architecture. They allow representing 3D features as 2D
    feature maps, enabling efficient 2D convolutions that implicitly operate
    globally along the compressed dimension.
    """

    b_x_y_z_c = "b_x_y_z_c"
    b_c_x_y_z = "b_c_x_y_z"

    # Factorized (compressed) 3D to 2D memory formats
    b_zc_x_y = "b_zc_x_y"
    b_xc_y_z = "b_xc_y_z"
    b_yc_x_z = "b_yc_x_z"

grid_mem_format2str_format = {
    GridFeaturesMemoryFormat.b_x_y_z_c: "b_x_y_z_c",
    GridFeaturesMemoryFormat.b_c_x_y_z: "b_c_x_y_z",
    GridFeaturesMemoryFormat.b_zc_x_y: "b_zc_x_y",
    GridFeaturesMemoryFormat.b_xc_y_z: "b_xc_y_z",
    GridFeaturesMemoryFormat.b_yc_x_z: "b_yc_x_z",
}

def convert_to_b_x_y_z_c(
    tensor: Tensor,
    from_memory_format: GridFeaturesMemoryFormat,
    num_channels: int,
) -> Tensor:
    r"""Convert tensor from any format to b_x_y_z_c format.

    Parameters
    ----------
    tensor : torch.Tensor
        Input tensor in the specified memory format.
    from_memory_format : GridFeaturesMemoryFormat
        Current memory format of the tensor.
    num_channels : int
        Number of feature channels.

    Returns
    -------
    torch.Tensor
        Tensor in b_x_y_z_c format with shape :math:`(B, X, Y, Z, C)`.

    Raises
    ------
    ValueError
        If the memory format is unsupported.
    """
    if from_memory_format == GridFeaturesMemoryFormat.b_zc_x_y:
        B, D_C, H, W = tensor.shape
        D, rem = divmod(D_C, num_channels)
        if rem != 0:
            raise ValueError("Number of channels does not match.")
        return tensor.reshape(B, D, num_channels, H, W).permute(0, 3, 4, 1, 2)

    elif from_memory_format == GridFeaturesMemoryFormat.b_xc_y_z:
        B, H_C, W, D = tensor.shape
        H, rem = divmod(H_C, num_channels)
        if rem != 0:
            raise ValueError("Number of channels does not match.")
        return tensor.reshape(B, H, num_channels, W, D).permute(0, 1, 3, 4, 2)

    elif from_memory_format == GridFeaturesMemoryFormat.b_yc_x_z:
        B, W_C, H, D = tensor.shape
        W, rem = divmod(W_C, num_channels)
        if rem != 0:
            raise ValueError("Number of channels does not match.")
        return tensor.reshape(B, W, num_channels, H, D).permute(0, 3, 1, 4, 2)

    elif from_memory_format == GridFeaturesMemoryFormat.b_c_x_y_z:
        return tensor.permute(0, 2, 3, 4, 1)

    else:
        raise ValueError(f"Unsupported memory format: {from_memory_format}")

def convert_from_b_x_y_z_c(
    tensor: Tensor,
    to_memory_format: GridFeaturesMemoryFormat,
) -> Tensor:
    r"""Convert tensor from b_x_y_z_c format to target format.

    Parameters
    ----------
    tensor : torch.Tensor
        Input tensor in b_x_y_z_c format with shape :math:`(B, X, Y, Z, C)`.
    to_memory_format : GridFeaturesMemoryFormat
        Target memory format.

    Returns
    -------
    torch.Tensor
        Tensor in the target memory format.

    Raises
    ------
    ValueError
        If the target memory format is unsupported.
    """
    B, H, W, D, C = tensor.shape

    if to_memory_format == GridFeaturesMemoryFormat.b_zc_x_y:
        return tensor.permute(0, 3, 4, 1, 2).reshape(B, D * C, H, W)

    elif to_memory_format == GridFeaturesMemoryFormat.b_xc_y_z:
        return tensor.permute(0, 1, 4, 2, 3).reshape(B, H * C, W, D)

    elif to_memory_format == GridFeaturesMemoryFormat.b_yc_x_z:
        return tensor.permute(0, 2, 4, 1, 3).reshape(B, W * C, H, D)

    elif to_memory_format == GridFeaturesMemoryFormat.b_c_x_y_z:
        return tensor.permute(0, 4, 1, 2, 3)

    else:
        raise ValueError(f"Unsupported memory format: {to_memory_format}")

class GridFeatures:
    r"""Dense features defined on a regular 3D grid.

    This class represents volumetric feature data on a regular grid. It supports
    multiple memory formats, including factorized formats where one spatial
    dimension is compressed into the channel dimension for efficient 2D convolutions.

    Parameters
    ----------
    vertices : torch.Tensor
        Grid vertex coordinates of shape :math:`(B, X, Y, Z, 3)`.
    features : torch.Tensor
        Grid features. Shape depends on ``memory_format``:

        - ``b_x_y_z_c``: :math:`(B, X, Y, Z, C)`
        - ``b_c_x_y_z``: :math:`(B, C, X, Y, Z)`
        - ``b_zc_x_y``: :math:`(B, Z \cdot C, X, Y)`
        - ``b_xc_y_z``: :math:`(B, X \cdot C, Y, Z)`
        - ``b_yc_x_z``: :math:`(B, Y \cdot C, X, Z)`

    memory_format : GridFeaturesMemoryFormat, optional
        Memory layout of the features. Default is ``b_x_y_z_c``.
    grid_shape : Tuple[int, int, int], optional
        Grid resolution (X, Y, Z). Required for compressed formats.
    num_channels : int, optional
        Number of feature channels. Required for compressed formats.

    Attributes
    ----------
    vertices : torch.Tensor
        Grid vertex coordinates.
    features : torch.Tensor
        Grid feature values.
    memory_format : GridFeaturesMemoryFormat
        Current memory format.
    grid_shape : Tuple[int, int, int]
        Grid resolution (X, Y, Z).
    num_channels : int
        Number of feature channels.
    batch_size : int
        Batch size.

    Examples
    --------
    >>> import torch
    >>> from physicsnemo.models.figconvnet.geometries import GridFeatures
    >>> vertices = torch.randn(2, 32, 32, 32, 3)
    >>> features = torch.randn(2, 32, 32, 32, 64)
    >>> gf = GridFeatures(vertices, features)
    >>> gf.resolution
    (32, 32, 32)

    Note
    ----
    The factorized memory formats are central to the FIGConvNet architecture,
    enabling efficient implicit global convolutions through 2D operations.

    See Also
    --------
    :class:`GridFeaturesMemoryFormat`
    :class:`PointFeatures`
    """

    memory_format: GridFeaturesMemoryFormat

    def __init__(
        self,
        vertices: Tensor,
        features: Tensor,
        memory_format: GridFeaturesMemoryFormat = GridFeaturesMemoryFormat.b_x_y_z_c,
        grid_shape: Optional[Tuple[int, int, int]] = None,
        num_channels: Optional[int] = None,
    ) -> None:
        self.memory_format = memory_format
        self.vertices = vertices
        self.features = features
        self.check()

        # Infer grid shape and channels from tensor shape for standard format
        if memory_format == GridFeaturesMemoryFormat.b_x_y_z_c:
            B, H, W, D, C = self.features.shape
            self.grid_shape = (H, W, D)
            self.num_channels = C
        else:
            # For compressed formats, shape info must be provided
            if grid_shape is None:
                raise ValueError("grid_shape must be provided for compressed formats.")
            if num_channels is None:
                raise ValueError(
                    "num_channels must be provided for compressed formats."
                )
            self.grid_shape = grid_shape
            self.num_channels = num_channels
            self.memory_format = memory_format

        self.batch_size = len(features)

    @staticmethod
    def from_conv_output(
        conv_output: Tensor,
        vertices: Tensor,
        memory_format: GridFeaturesMemoryFormat,
        grid_shape: Tuple[int, int, int],
        num_channels: int,
    ) -> "GridFeatures":
        r"""Create GridFeatures from convolutional layer output.

        This factory method properly interprets the output of 2D convolutions
        operating on factorized grid representations.

        Parameters
        ----------
        conv_output : torch.Tensor
            Output tensor from a convolutional layer.
        vertices : torch.Tensor
            Grid vertex coordinates.
        memory_format : GridFeaturesMemoryFormat
            Memory format of the convolution output.
        grid_shape : Tuple[int, int, int]
            Original grid resolution (X, Y, Z).
        num_channels : int
            Number of output channels from the convolution.

        Returns
        -------
        GridFeatures
            New GridFeatures object with the given memory format.

        Raises
        ------
        ValueError
            If the memory format is unsupported or dimensions don't match.
        """
        # Verify spatial dimensions match the expected memory format
        rem = 0
        if memory_format == GridFeaturesMemoryFormat.b_zc_x_y:
            B, DC, H, W = conv_output.shape
            D, rem = divmod(DC, num_channels)
            if D != grid_shape[2]:
                raise ValueError("Spatial dimension D does not match.")

        elif memory_format == GridFeaturesMemoryFormat.b_xc_y_z:
            B, HC, W, D = conv_output.shape
            H, rem = divmod(HC, num_channels)
            if H != grid_shape[0]:
                raise ValueError("Spatial dimension H does not match.")

        elif memory_format == GridFeaturesMemoryFormat.b_yc_x_z:
            B, WC, H, D = conv_output.shape
            W, rem = divmod(WC, num_channels)
            if W != grid_shape[1]:
                raise ValueError("Spatial dimension W does not match.")

        elif memory_format == GridFeaturesMemoryFormat.b_c_x_y_z:
            B, C, H, W, D = conv_output.shape
            if C != num_channels:
                raise ValueError("Number of channels does not match.")

        else:
            raise ValueError("Unsupported memory format.")

        if rem != 0:
            raise ValueError("Number of channels does not match.")

        return GridFeatures(
            vertices=vertices,
            features=conv_output,
            memory_format=memory_format,
            grid_shape=grid_shape,
            num_channels=num_channels,
        )

    def channel_size(
        self, memory_format: Optional[GridFeaturesMemoryFormat] = None
    ) -> int:
        r"""Get the effective channel dimension size for a memory format.

        For factorized formats, this includes the compressed spatial dimension.

        Parameters
        ----------
        memory_format : GridFeaturesMemoryFormat, optional
            Memory format to compute channel size for. Uses current format if None.

        Returns
        -------
        int
            Effective channel dimension size.
        """
        if memory_format is None:
            memory_format = self.memory_format

        if memory_format == GridFeaturesMemoryFormat.b_x_y_z_c:
            return self.num_channels
        elif memory_format == GridFeaturesMemoryFormat.b_c_x_y_z:
            return self.num_channels
        elif memory_format == GridFeaturesMemoryFormat.b_xc_y_z:
            return self.num_channels * self.grid_shape[0]
        elif memory_format == GridFeaturesMemoryFormat.b_yc_x_z:
            return self.num_channels * self.grid_shape[1]
        elif memory_format == GridFeaturesMemoryFormat.b_zc_x_y:
            return self.num_channels * self.grid_shape[2]

    def check(self) -> None:
        r"""Validate tensor shapes and consistency.

        Raises
        ------
        ValueError
            If tensor shapes are invalid.
        """
        if self.vertices.ndim != 5:
            raise ValueError(f"Expected 5D vertices tensor, got {self.vertices.ndim}D")
        if self.vertices.shape[-1] != 3:
            raise ValueError(f"Expected 3D coordinates, got {self.vertices.shape[-1]}D")

        spatial_dims = self.vertices.shape[-4:-1]

        if self.memory_format == GridFeaturesMemoryFormat.b_x_y_z_c:
            if self.features.ndim != 5:
                raise ValueError(
                    f"Expected 5D features tensor for b_x_y_z_c format, got {self.features.ndim}D"
                )
            if spatial_dims != self.features.shape[1:4]:
                raise ValueError(
                    f"Spatial dimensions mismatch: vertices {spatial_dims} vs features {self.features.shape[1:4]}"
                )
            if self.vertices.shape[-1] != 3:
                raise ValueError("Expected 3D coordinates for vertices")

        elif self.memory_format == GridFeaturesMemoryFormat.b_c_x_y_z:
            if self.features.ndim != 5:
                raise ValueError(
                    f"Expected 5D features tensor for b_c_x_y_z format, got {self.features.ndim}D"
                )
        else:
            # Factorized formats have 4D feature tensors
            if self.features.ndim != 4:
                raise ValueError(
                    f"Expected 4D features tensor for factorized format, got {self.features.ndim}D"
                )

    @property
    def batch_features(self) -> Float[Tensor, "B C H W D"]:
        r"""Get features in b_c_x_y_z format.

        Returns
        -------
        torch.Tensor
            Features of shape :math:`(B, C, X, Y, Z)`.

        Raises
        ------
        ValueError
            If current format cannot be converted.
        """
        if self.memory_format == GridFeaturesMemoryFormat.b_x_y_z_c:
            return self.features.permute(0, 4, 1, 2, 3)
        elif self.memory_format == GridFeaturesMemoryFormat.b_c_x_y_z:
            return self.features
        else:
            raise ValueError("Unsupported memory format.")

    @property
    def point_features(self) -> PointFeatures:
        r"""Convert grid features to point features.

        Flattens the grid structure to create a PointFeatures object where
        each grid cell becomes a point.

        Returns
        -------
        PointFeatures
            Point features with flattened grid data.
        """
        if self.memory_format == GridFeaturesMemoryFormat.b_c_x_y_z:
            permuted_features = self.features.permute(0, 2, 3, 4, 1)
        elif self.memory_format == GridFeaturesMemoryFormat.b_x_y_z_c:
            # Crop features to grid_shape if needed
            grid_shape = self.grid_shape
            if (
                self.features.shape[1] > grid_shape[0]
                or self.features.shape[2] > grid_shape[1]
                or self.features.shape[3] > grid_shape[2]
            ):
                permuted_features = self.features[
                    :, : grid_shape[0], : grid_shape[1], : grid_shape[2]
                ]
            else:
                permuted_features = self.features
        else:
            raise ValueError(
                f"Cannot convert {self.memory_format} directly to point features"
            )

        return PointFeatures(
            self.vertices.flatten(1, 3), permuted_features.flatten(1, 3)
        )

    @property
    def resolution(self) -> Tuple[int, int, int]:
        r"""Get the grid resolution.

        Returns
        -------
        Tuple[int, int, int]
            Grid resolution (X, Y, Z).
        """
        return self.grid_shape

    def to(
        self,
        device: Optional[torch.device] = None,
        memory_format: Optional[GridFeaturesMemoryFormat] = None,
    ) -> "GridFeatures":
        r"""Move to device and/or convert memory format.

        Parameters
        ----------
        device : torch.device, optional
            Target device.
        memory_format : GridFeaturesMemoryFormat, optional
            Target memory format.

        Returns
        -------
        GridFeatures
            Self, with updated device and/or format.
        """
        if device is None and memory_format is None:
            raise ValueError("At least one of device or memory_format must be provided")

        # Move to device if specified
        if device is not None:
            self.vertices = self.vertices.to(device)
            self.features = self.features.to(device)

        # Convert memory format if specified
        if memory_format is not None:
            # Step 1: Convert to b_x_y_z_c format (canonical intermediate)
            if self.memory_format != GridFeaturesMemoryFormat.b_x_y_z_c:
                self.features = convert_to_b_x_y_z_c(
                    self.features, self.memory_format, self.num_channels
                )

            # Step 2: Convert from b_x_y_z_c to target format
            if memory_format != GridFeaturesMemoryFormat.b_x_y_z_c:
                self.features = convert_from_b_x_y_z_c(self.features, memory_format)

            self.memory_format = memory_format

        return self

    def __repr__(self) -> str:
        """Return string representation."""
        return f"GridFeatures(vertices={self.vertices.shape}, features={self.features.shape})"

    def __add__(self, other: "GridFeatures") -> "GridFeatures":
        """Add features element-wise, preserving vertices and format."""
        if self.batch_size != other.batch_size:
            raise ValueError(
                f"Batch size mismatch: {self.batch_size} vs {other.batch_size}"
            )
        if self.features.shape != other.features.shape:
            raise ValueError(
                f"Feature shape mismatch: {self.features.shape} vs {other.features.shape}"
            )
        return GridFeatures(
            self.vertices,
            self.features + other.features,
            self.memory_format,
            grid_shape=self.grid_shape,
            num_channels=self.num_channels,
        )

    def strided_vertices(self, resolution: Tuple[int, int, int]) -> Tensor:
        r"""Get vertices at a different resolution via striding or interpolation.

        Parameters
        ----------
        resolution : Tuple[int, int, int]
            Target resolution (X, Y, Z).

        Returns
        -------
        torch.Tensor
            Vertices of shape :math:`(B, X', Y', Z', 3)` at target resolution.
        """
        if self.vertices.ndim != 5:
            raise ValueError(f"Expected 5D vertices tensor, got {self.vertices.ndim}D")
        if len(resolution) != 3:
            raise ValueError(f"Expected 3D resolution tuple, got {len(resolution)}D")

        if self.resolution == resolution:
            return self.vertices

        # Try integer striding first
        if (
            self.resolution[0] % resolution[0] == 0
            and self.resolution[1] % resolution[1] == 0
            and self.resolution[2] % resolution[2] == 0
        ):
            stride = (
                self.resolution[0] // resolution[0],
                self.resolution[1] // resolution[1],
                self.resolution[2] // resolution[2],
            )
            vertices = self.vertices[:, :: stride[0], :: stride[1], :: stride[2]]
        else:
            # Use grid_sample for non-integer resampling
            grid_points = grid_init(
                bb_max=(1, 1, 1), bb_min=(-1, -1, -1), resolution=resolution
            )  # (res[0], res[1], res[2], 3)
            grid_points = grid_points.unsqueeze(0).to(self.vertices.device)

            # Interpolate vertex coordinates
            sampled_vertices = F.grid_sample(
                self.vertices.permute(0, 4, 1, 2, 3),  # move coords to channel dim
                grid_points.expand(self.batch_size, -1, -1, -1, -1),
                align_corners=True,
            )
            vertices = sampled_vertices.permute(0, 2, 3, 4, 1)  # move coords back

        if vertices.shape[-4:-1] != resolution:
            raise ValueError(
                f"Output vertices resolution mismatch: {vertices.shape[-4:-1]} vs {resolution}"
            )
        return vertices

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

class AABBGridFeatures(GridFeatures):
    r"""Grid features initialized from an axis-aligned bounding box.

    Creates grid features with vertices spanning the specified bounding box
    and features initialized using sinusoidal positional encoding.

    Parameters
    ----------
    aabb_max : Tuple[float, float, float]
        Maximum coordinates of the bounding box.
    aabb_min : Tuple[float, float, float]
        Minimum coordinates of the bounding box.
    resolution : Union[torch.Tensor, List[int]]
        Grid resolution along each axis.
    pos_encode_dim : int, optional, default=32
        Dimension of sinusoidal positional encoding.

    Note
    ----
    This class is primarily used internally to create query grids for
    point-to-grid conversion operations.
    """

    def __init__(
        self,
        aabb_max: Tuple[float, float, float],
        aabb_min: Tuple[float, float, float],
        resolution: Union[Int[Tensor, "3"], List[int]],
        pos_encode_dim: int = 32,
    ):
        grid = grid_init(aabb_max, aabb_min, resolution)
        feat = SinusoidalEncoding(pos_encode_dim, data_range=aabb_max[0] - aabb_min[0])(
            grid
        )
        super().__init__(grid.unsqueeze(0), feat.view(1, *resolution, -1))

class PointFeatureToGrid(nn.Module):
    r"""Convert point features to grid features.

    This module projects point cloud features onto a regular 3D grid using
    graph convolution. For each grid cell, features are aggregated from
    nearby points using the specified neighbor search and reduction operations.

    Parameters
    ----------
    in_channels : int
        Number of input feature channels.
    out_channels : int
        Number of output feature channels.
    aabb_max : Tuple[float, float, float]
        Maximum coordinates of the bounding box.
    aabb_min : Tuple[float, float, float]
        Minimum coordinates of the bounding box.
    voxel_size : float, optional, default=None
        Voxel size for grid construction. Either this or ``resolution`` must be provided.
    resolution : Union[torch.Tensor, List[int]], optional, default=None
        Grid resolution. Either this or ``voxel_size`` must be provided.
    use_rel_pos : bool, optional, default=True
        Whether to use relative positions in convolution.
    use_rel_pos_encode : bool, optional, default=False
        Whether to use sinusoidal positional encoding.
    pos_encode_dim : int, optional, default=32
        Dimension of positional encoding.
    reductions : List[REDUCTION_TYPES], optional, default=["mean"]
        Reduction operations for aggregating features.
    neighbor_search_type : Literal["radius", "knn"], optional, default="radius"
        Type of neighbor search.
    knn_k : int, optional, default=16
        Number of neighbors for KNN search.
    radius : float, optional, default=sqrt(3)
        Search radius (diagonal of a unit cube by default).

    Forward
    -------
    point_features : PointFeatures
        Input point features of shape :math:`(B, N, C_{in})`.

    Outputs
    -------
    GridFeatures
        Grid features of shape :math:`(B, X, Y, Z, C_{out})`.

    Examples
    --------
    >>> import torch
    >>> from physicsnemo.models.figconvnet.geometries import PointFeatures
    >>> converter = PointFeatureToGrid(
    ...     in_channels=32, out_channels=64,
    ...     aabb_max=(1, 1, 1), aabb_min=(0, 0, 0),
    ...     resolution=[32, 32, 32]
    ... )
    >>> vertices = torch.randn(2, 1000, 3)
    >>> features = torch.randn(2, 1000, 32)
    >>> pf = PointFeatures(vertices, features)
    >>> gf = converter(pf)

    See Also
    --------
    :class:`GridFeatureToPoint`
    :class:`~physicsnemo.models.figconvnet.point_feature_conv.PointFeatureConv`
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        aabb_max: Tuple[float, float, float],
        aabb_min: Tuple[float, float, float],
        voxel_size: Optional[float] = None,
        resolution: Optional[Union[Int[Tensor, "3"], List[int]]] = None,
        use_rel_pos: bool = True,
        use_rel_pos_encode: bool = False,
        pos_encode_dim: int = 32,
        reductions: List[REDUCTION_TYPES] = ["mean"],
        neighbor_search_type: Literal["radius", "knn"] = "radius",
        knn_k: int = 16,
        radius: float = math.sqrt(3),  # diagonal of a unit cube
    ) -> None:
        super().__init__()
        if resolution is None:
            if voxel_size is None:
                raise ValueError("Either resolution or voxel_size must be provided")
            resolution = (
                int((aabb_max[0] - aabb_min[0]) / voxel_size),
                int((aabb_max[1] - aabb_min[1]) / voxel_size),
                int((aabb_max[2] - aabb_min[2]) / voxel_size),
            )
        if voxel_size is None:
            if resolution is None:
                raise ValueError("Either resolution or voxel_size must be provided")
        if isinstance(resolution, Tensor):
            resolution = resolution.tolist()
        self.resolution = resolution
        for i in range(3):
            if aabb_max[i] <= aabb_min[i]:
                raise ValueError(
                    f"aabb_max[{i}] ({aabb_max[i]}) must be greater than aabb_min[{i}] ({aabb_min[i]})"
                )
        self.grid_features = AABBGridFeatures(
            aabb_max, aabb_min, resolution, pos_encode_dim=pos_encode_dim
        )
        # Find per axis scaler that scales the vertices to [0, resolution[0]] x [0, resolution[1]] x [0, resolution[2]]
        vertices_scaler = torch.FloatTensor(
            [
                resolution[0] / (aabb_max[0] - aabb_min[0]),
                resolution[1] / (aabb_max[1] - aabb_min[1]),
                resolution[2] / (aabb_max[2] - aabb_min[2]),
            ]
        )
        self.conv = PointFeatureConv(
            radius=radius,
            in_channels=in_channels,
            out_channels=out_channels,
            provided_in_channels=3 * pos_encode_dim,
            use_rel_pos=use_rel_pos,
            use_rel_pos_encode=use_rel_pos_encode,
            pos_encode_dim=pos_encode_dim,
            neighbor_search_vertices_scaler=vertices_scaler,
            out_point_feature_type="provided",
            reductions=reductions,
            neighbor_search_type=neighbor_search_type,
            knn_k=knn_k,
        )

    def forward(self, point_features: PointFeatures) -> GridFeatures:
        # match the batch size of points
        self.grid_features.to(device=point_features.vertices.device)
        grid_point_features = self.grid_features.point_features.expand_batch_size(
            point_features.batch_size
        )

        out_point_features = self.conv(
            point_features,
            grid_point_features,
        )

        B, _, C = out_point_features.features.shape
        grid_feature = GridFeatures(
            out_point_features.vertices.reshape(B, *self.resolution, 3),
            out_point_features.features.view(B, *self.resolution, C),
        )
        return grid_feature


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        p = self.profile
        self.conv = PointFeatureToGrid(p['channels'],p['out_channels'],(1.,1.,1.),(0.,0.,0.),resolution=p['shape'],use_rel_pos_encode=True)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        vertices, features = inputs
        return self.conv(PointFeatures(vertices, features)).features
