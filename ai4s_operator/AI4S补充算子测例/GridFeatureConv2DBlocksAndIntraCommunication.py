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

"""GridFeatureConv2DBlocksAndIntraCommunication

Implementation: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/physicsnemo/models/figconvnet/grid_feature_group.py#L499
Profile source: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/physicsnemo/models/figconvnet/figconvunet.py#L289
The FIGConvUNet default block applies residual convolutions to three factorized orientations, samples the other grids at each grid’s vertices, sums the sampled features, then applies GELU. Feature maps at the block boundary are synthetic.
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

PROFILES = {'official-three-plane-down': {'shapes': ((2, 128, 128), (128, 2, 128), (128, 128, 2)), 'formats': ('b_xc_y_z', 'b_yc_x_z', 'b_zc_x_y'), 'channels': 3, 'out_channels': 4, 'stride': 2, 'up_stride': None, 'kernel': 9}, 'official-three-plane-up': {'shapes': ((2, 64, 64), (64, 2, 64), (64, 64, 2)), 'formats': ('b_xc_y_z', 'b_yc_x_z', 'b_zc_x_y'), 'channels': 4, 'out_channels': 3, 'stride': 1, 'up_stride': 2, 'kernel': 9}}
DEFAULT_PROFILE = 'official-three-plane-down'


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
    return [torch.randn(1, *shape, profile['channels'], generator=generator) for shape in profile['shapes']]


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

class GridFeaturePadToMatch(nn.Module):
    r"""Pad or crop grid features to match a reference resolution.

    This module adjusts the spatial dimensions of grid features to match
    a reference grid, either by padding with zeros or cropping.

    Parameters
    ----------
    None

    Forward
    -------
    ref_grid : GridFeatures
        Reference grid defining target resolution.
    x_grid : GridFeatures
        Grid to be padded/cropped.

    Outputs
    -------
    GridFeatures
        Grid features with spatial dimensions matching reference.

    Note
    ----
    Both grids must have the same memory format (cannot be ``b_x_y_z_c``).
    """

    def forward(self, ref_grid: GridFeatures, x_grid: GridFeatures) -> GridFeatures:
        r"""Pad or crop grid to match reference.

        Parameters
        ----------
        ref_grid : GridFeatures
            Reference grid defining target dimensions.
        x_grid : GridFeatures
            Grid to be modified.

        Returns
        -------
        GridFeatures
            Modified grid matching reference dimensions.
        """
        if ref_grid.memory_format != x_grid.memory_format:
            raise ValueError(
                f"Memory format mismatch: ref_grid has {ref_grid.memory_format}, "
                f"x_grid has {x_grid.memory_format}"
            )
        if x_grid.memory_format == GridFeaturesMemoryFormat.b_x_y_z_c:
            raise ValueError(
                "b_x_y_z_c memory format is not supported for GridFeaturePadToMatch"
            )

        if x_grid.memory_format == GridFeaturesMemoryFormat.b_c_x_y_z:
            # Handle 3D grid format
            x = x_grid.batch_features
            height, width, depth = x_grid.resolution
            ref_height, ref_width, ref_depth = ref_grid.resolution

            # Compute padding/cropping needed
            pad_height = ref_height - height
            pad_width = ref_width - width
            pad_depth = ref_depth - depth

            # Crop if any dimension is negative
            if pad_height < 0 or pad_width < 0 or pad_depth < 0:
                x = x[:, :, :ref_height, :ref_width, :ref_depth]

            # Pad if any dimension is positive
            if pad_height > 0 or pad_width > 0 or pad_depth > 0:
                x = F.pad(x, (0, pad_depth, 0, pad_width, 0, pad_height), "constant", 0)

            return GridFeatures(
                vertices=ref_grid.vertices,
                features=x,
                memory_format=x_grid.memory_format,
                grid_shape=ref_grid.grid_shape,
                num_channels=x_grid.num_channels,
            )

        else:
            # Handle 2D factorized formats
            x = x_grid.features
            ref = ref_grid.features
            height, width = x.shape[2], x.shape[3]
            ref_height, ref_width = ref.shape[2], ref.shape[3]

            pad_height = ref_height - height
            pad_width = ref_width - width

            # Crop if needed
            if pad_height < 0 or pad_width < 0:
                x = x[:, :, :ref_height, :ref_width]

            # Pad if needed
            if pad_height > 0 or pad_width > 0:
                x = F.pad(x, (0, pad_width, 0, pad_height), "constant", 0)

            return GridFeatures(
                vertices=ref_grid.vertices,
                features=x,
                memory_format=x_grid.memory_format,
                grid_shape=ref_grid.grid_shape,
                num_channels=x_grid.num_channels,
            )

class GridFeatureConv2d(nn.Module):
    r"""2D convolution for factorized grid features.

    This module applies 2D convolution to factorized grid representations.
    It is equivalent to a 3D convolution with kernel size :math:`K \times K
    \times (2D + 1)`, where :math:`K` is the kernel size and :math:`D` is the
    size of the compressed (low resolution) dimension.

    This makes the convolution effectively global along the compressed dimension
    while being local along the high-resolution dimensions.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    kernel_size : int
        Size of the convolutional kernel.
    compressed_spatial_dim : int, optional, default=1
        Size of the compressed spatial dimension. This is multiplied with
        the channel dimension in the factorized representation.
    stride : int, optional, default=1
        Stride of the convolution.
    up_stride : int, optional, default=None
        If provided, uses transposed convolution for upsampling with this stride.
    padding : int, optional, default=None
        Padding for the convolution. Defaults to ``(kernel_size - 1) // 2``.
    output_padding : int, optional, default=None
        Output padding for transposed convolution.
    bias : bool, optional, default=True
        Whether to include a bias term.

    Forward
    -------
    grid_features : GridFeatures
        Input grid features in a factorized memory format.

    Outputs
    -------
    GridFeatures
        Convolved grid features.

    Note
    ----
    The input must be in a factorized memory format (``b_zc_x_y``, ``b_xc_y_z``,
    or ``b_yc_x_z``), not in the standard 3D formats.

    Examples
    --------
    >>> import torch
    >>> from physicsnemo.models.figconvnet.geometries import GridFeatures, GridFeaturesMemoryFormat
    >>> conv = GridFeatureConv2d(in_channels=32, out_channels=64, kernel_size=3, compressed_spatial_dim=2)
    >>> # Input features in factorized format (B, compressed_dim * C, H, W)
    >>> vertices = torch.randn(2, 128, 128, 2, 3)
    >>> features = torch.randn(2, 64, 128, 128)  # 2 * 32 = 64 channels
    >>> gf = GridFeatures(vertices, features, GridFeaturesMemoryFormat.b_zc_x_y, (128, 128, 2), 32)
    >>> out = conv(gf)
    >>> out.num_channels
    64
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        compressed_spatial_dim: int = 1,
        stride: Optional[int] = 1,
        up_stride: Optional[int] = None,
        padding: Optional[int] = None,
        output_padding: Optional[int] = None,
        bias: bool = True,
    ):
        super().__init__()

        if up_stride is None:
            # Standard convolution for downsampling or same-resolution
            self.conv = nn.Conv2d(
                in_channels=in_channels * compressed_spatial_dim,
                out_channels=out_channels * compressed_spatial_dim,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding if padding is not None else (kernel_size - 1) // 2,
                bias=bias,
            )
        else:
            # Transposed convolution for upsampling
            self.conv = nn.ConvTranspose2d(
                in_channels=in_channels * compressed_spatial_dim,
                out_channels=out_channels * compressed_spatial_dim,
                kernel_size=kernel_size,
                stride=up_stride,
                output_padding=output_padding if output_padding is not None else 0,
                bias=bias,
            )
        self.out_channels = out_channels

    def forward(self, grid_features: GridFeatures) -> GridFeatures:
        r"""Apply convolution to grid features.

        Parameters
        ----------
        grid_features : GridFeatures
            Input grid features in factorized format.

        Returns
        -------
        GridFeatures
            Convolved grid features.
        """
        # Verify input is in a factorized format
        if (
            grid_features.memory_format == GridFeaturesMemoryFormat.b_x_y_z_c
            or grid_features.memory_format == GridFeaturesMemoryFormat.b_c_x_y_z
        ):
            raise ValueError(
                f"GridFeatureConv2d requires factorized memory format, "
                f"got {grid_features.memory_format}"
            )

        # Apply 2D convolution
        plane_view = grid_features.features
        plane_view = self.conv(plane_view)

        # Construct output GridFeatures
        out_grid_features = GridFeatures.from_conv_output(
            plane_view,
            grid_features.vertices,
            grid_features.memory_format,
            grid_features.grid_shape,
            self.out_channels,
        )
        return out_grid_features

class LayerNorm2d(nn.LayerNorm):
    r"""LayerNorm for 2D feature maps.

    Applies layer normalization to 2D feature maps by permuting to channels-last
    format, applying normalization, and permuting back.

    Parameters
    ----------
    normalized_shape : int or tuple
        Input shape from an expected input of size
        :math:`(*, normalized\_shape[0], normalized\_shape[1], ...)`.

    Forward
    -------
    x : torch.Tensor
        Input tensor of shape :math:`(B, C, H, W)`.

    Outputs
    -------
    torch.Tensor
        Normalized tensor of shape :math:`(B, C, H, W)`.
    """

    def forward(self, x: Tensor) -> Tensor:
        r"""Apply layer normalization to 2D features.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape :math:`(B, C, H, W)`.

        Returns
        -------
        torch.Tensor
            Normalized tensor.
        """
        # Permute to channels-last: (B, C, H, W) -> (B, H, W, C)
        x = x.permute(0, 2, 3, 1)

        # Apply layer norm
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)

        # Permute back: (B, H, W, C) -> (B, C, H, W)
        x = x.permute(0, 3, 1, 2)

        return x

class GridFeatureTransform(nn.Module):
    r"""Apply a transform to grid feature tensors.

    Wraps an arbitrary transform (e.g., normalization, activation) to operate
    on the feature tensors within GridFeatures objects.

    Parameters
    ----------
    transform : nn.Module
        Transform module to apply to the feature tensor.

    Forward
    -------
    grid_features : GridFeatures
        Input grid features.

    Outputs
    -------
    GridFeatures
        Transformed grid features.

    Examples
    --------
    >>> import torch.nn as nn
    >>> transform = GridFeatureTransform(nn.GELU())
    """

    def __init__(self, transform: nn.Module) -> None:
        super().__init__()
        self.feature_transform = transform

    def forward(self, grid_features: GridFeatures) -> GridFeatures:
        r"""Apply transform to grid features.

        Parameters
        ----------
        grid_features : GridFeatures
            Input grid features.

        Returns
        -------
        GridFeatures
            Transformed grid features.
        """
        if grid_features.memory_format == GridFeaturesMemoryFormat.b_x_y_z_c:
            raise ValueError(
                "b_x_y_z_c memory format is not supported for GridFeatureTransform"
            )

        if grid_features.memory_format == GridFeaturesMemoryFormat.b_c_x_y_z:
            batch_view = grid_features.batch_features
            if batch_view.ndim != 5:
                raise ValueError(f"Expected 5D batch_features, got {batch_view.ndim}D")
        else:
            batch_view = grid_features.features
            if batch_view.ndim == 3:
                raise ValueError(
                    "Unexpected 3D features tensor in GridFeatureTransform"
                )

        # Apply the transform
        batch_view = self.feature_transform(batch_view)

        # Construct output GridFeatures
        out_grid_features = GridFeatures.from_conv_output(
            batch_view,
            grid_features.vertices,
            grid_features.memory_format,
            grid_features.grid_shape,
            grid_features.num_channels,
        )
        return out_grid_features

class GridFeatureConv2dBlock(nn.Module):
    r"""Residual block with two GridFeatureConv2d layers.

    A standard residual block architecture consisting of:
    1. First convolution (with optional stride/upsampling)
    2. Normalization and activation
    3. Second convolution (same resolution)
    4. Normalization
    5. Skip connection (with optional projection)
    6. Final activation

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    kernel_size : int
        Convolution kernel size.
    compressed_spatial_dim : int, optional, default=1
        Size of compressed spatial dimension.
    stride : int, optional, default=1
        Downsampling stride for first convolution.
    up_stride : int, optional, default=None
        Upsampling stride for transposed convolution.
    apply_nonlinear_at_end : bool, optional, default=True
        Whether to apply activation after the skip connection.

    Forward
    -------
    grid_features : GridFeatures
        Input grid features.

    Outputs
    -------
    GridFeatures
        Processed grid features.

    Note
    ----
    The skip connection is automatically adjusted via strided convolution
    or identity based on stride and channel dimensions.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        compressed_spatial_dim: int = 1,
        stride: Optional[int] = 1,
        up_stride: Optional[int] = None,
        apply_nonlinear_at_end: bool = True,
    ):
        super().__init__()

        # First convolution: handles stride/upsampling
        self.conv1 = GridFeatureConv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size if up_stride is None else up_stride,
            stride=stride,
            up_stride=up_stride,
            compressed_spatial_dim=compressed_spatial_dim,
        )

        # Second convolution: maintains resolution
        self.conv2 = GridFeatureConv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=1,
            compressed_spatial_dim=compressed_spatial_dim,
            up_stride=None,
        )

        # Normalization layers
        self.norm1 = GridFeatureTransform(
            LayerNorm2d(out_channels * compressed_spatial_dim)
        )
        self.norm2 = GridFeatureTransform(
            LayerNorm2d(out_channels * compressed_spatial_dim)
        )
        self.apply_nonlinear_at_end = apply_nonlinear_at_end

        # Configure skip connection based on stride and channels
        if up_stride is None:
            if stride == 1 and in_channels == out_channels:
                # Identity shortcut
                self.shortcut = nn.Identity()
            elif stride == 1:
                # 1x1 conv for channel projection only
                self.shortcut = GridFeatureConv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    stride=1,
                    compressed_spatial_dim=compressed_spatial_dim,
                )
            elif stride > 1:
                # Strided conv for downsampling
                self.shortcut = GridFeatureConv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=stride,
                    stride=stride,
                    compressed_spatial_dim=compressed_spatial_dim,
                )
        else:
            # Transposed conv for upsampling
            self.shortcut = GridFeatureConv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=up_stride,
                up_stride=up_stride,
                compressed_spatial_dim=compressed_spatial_dim,
            )

        self.pad_to_match = GridFeaturePadToMatch()
        self.nonlinear = GridFeatureTransform(nn.GELU())

    def forward(self, grid_features: GridFeatures) -> GridFeatures:
        r"""Apply residual block to grid features.

        Parameters
        ----------
        grid_features : GridFeatures
            Input grid features.

        Returns
        -------
        GridFeatures
            Processed grid features.
        """
        # Main path: conv -> norm -> activation -> conv -> norm
        out = self.conv1(grid_features)
        out = self.nonlinear(self.norm1(out))
        out = self.norm2(self.conv2(out))

        # Shortcut path: project and pad to match
        shortcut = self.shortcut(grid_features)
        shortcut = self.pad_to_match(out, shortcut)

        # Residual connection
        out = out + shortcut

        # Optional final activation
        if self.apply_nonlinear_at_end:
            out = self.nonlinear(out)

        return out

class GridFeatureCat(nn.Module):
    r"""Concatenate two GridFeatures along the channel dimension.

    Parameters
    ----------
    None

    Forward
    -------
    grid_features : GridFeatures
        First grid features.
    other_grid_features : GridFeatures
        Second grid features.

    Outputs
    -------
    GridFeatures
        Concatenated grid features.

    Note
    ----
    Both inputs must have the same memory format and spatial dimensions.
    """

    def forward(
        self, grid_features: GridFeatures, other_grid_features: GridFeatures
    ) -> GridFeatures:
        r"""Concatenate grid features.

        Parameters
        ----------
        grid_features : GridFeatures
            First grid features.
        other_grid_features : GridFeatures
            Second grid features.

        Returns
        -------
        GridFeatures
            Concatenated grid features.
        """
        if grid_features.memory_format != other_grid_features.memory_format:
            raise ValueError(
                f"Memory format mismatch: {grid_features.memory_format} vs {other_grid_features.memory_format}"
            )
        # assert torch.allclose(grid_features.vertices, other_grid_features.vertices)

        orig_memory_format = grid_features.memory_format
        grid_features.to(memory_format=GridFeaturesMemoryFormat.b_c_x_y_z)
        other_grid_features.to(memory_format=GridFeaturesMemoryFormat.b_c_x_y_z)
        cat_grid_features = GridFeatures(
            vertices=grid_features.vertices,
            features=torch.cat(
                [grid_features.features, other_grid_features.features], dim=0
            ),
            memory_format=grid_features.memory_format,
            grid_shape=grid_features.grid_shape,
            num_channels=grid_features.num_channels + other_grid_features.num_channels,
        )
        cat_grid_features.to(memory_format=orig_memory_format)
        return cat_grid_features

class GridFeatureGroup:
    r"""Container for a set of factorized GridFeatures.

    This class represents a group of GridFeatures with different factorized
    representations (e.g., XY, XZ, YZ planes). Together, these factorized
    features can implicitly represent high-resolution 3D features.

    For example, with resolutions:
    - ``(high_res, high_res, low_res)`` for XY plane
    - ``(high_res, low_res, high_res)`` for XZ plane
    - ``(low_res, high_res, high_res)`` for YZ plane

    These can synthesize features at ``(high_res, high_res, high_res)`` through
    the :class:`GridFeatureGroupToPoint` module.

    Parameters
    ----------
    grid_features : List[GridFeatures]
        List of GridFeatures objects, one for each factorized representation.

    Attributes
    ----------
    grid_features : List[GridFeatures]
        The stored list of GridFeatures.

    Examples
    --------
    >>> from physicsnemo.models.figconvnet.geometries import GridFeatures
    >>> import torch
    >>> # Create three factorized grid features
    >>> gf1 = GridFeatures(torch.randn(2, 128, 128, 2, 3), torch.randn(2, 128, 128, 2, 32))
    >>> gf2 = GridFeatures(torch.randn(2, 128, 2, 128, 3), torch.randn(2, 128, 2, 128, 32))
    >>> gf3 = GridFeatures(torch.randn(2, 2, 128, 128, 3), torch.randn(2, 2, 128, 128, 32))
    >>> group = GridFeatureGroup([gf1, gf2, gf3])
    >>> len(group)
    3

    See Also
    --------
    :class:`~physicsnemo.models.figconvnet.geometries.GridFeatures`
    :class:`GridFeatureGroupToPoint`
    """

    grid_features: List[GridFeatures]

    def __init__(self, grid_features: List[GridFeatures]) -> None:
        if len(grid_features) == 0:
            raise ValueError("GridFeatureGroup requires at least one GridFeatures")
        self.grid_features = grid_features

    def to(
        self,
        device: Union[torch.device, str] = None,
        memory_format: GridFeaturesMemoryFormat = None,
    ) -> "GridFeatureGroup":
        r"""Move all grid features to device and/or convert memory format.

        Parameters
        ----------
        device : Union[torch.device, str], optional
            Target device.
        memory_format : GridFeaturesMemoryFormat, optional
            Target memory format for all grid features.

        Returns
        -------
        GridFeatureGroup
            Self, with updated device and/or format.
        """
        if device is None and memory_format is None:
            raise ValueError("At least one of device or memory_format must be provided")
        if device is not None:
            for grid_features in self.grid_features:
                grid_features.to(device=device)

        if memory_format is not None:
            for grid_features in self.grid_features:
                grid_features.to(memory_format=memory_format)
        return self

    def __getitem__(self, index: int) -> GridFeatures:
        """Get grid features at the specified index."""
        return self.grid_features[index]

    def __len__(self) -> int:
        """Return the number of grid features in the group."""
        return len(self.grid_features)

    def __iter__(self):
        """Iterate over grid features."""
        return iter(self.grid_features)

    def __repr__(self) -> str:
        """Return string representation."""
        out_str = "GridFeaturesGroup("
        for grid_features in self.grid_features:
            out_str += f"\n\t{grid_features}"
        out_str += "\n)"
        return out_str

    def __add__(self, other: "GridFeatureGroup") -> "GridFeatureGroup":
        """Element-wise addition of corresponding grid features."""
        if len(self) != len(other):
            raise ValueError(
                f"GridFeatureGroup size mismatch: {len(self)} vs {len(other)}"
            )
        grid_features = [item + other[i] for i, item in enumerate(self)]
        return GridFeatureGroup(grid_features)

class GridFeaturesGroupIntraCommunication(nn.Module):
    r"""Inter-grid communication for GridFeatureGroup.

    This module enables communication between the factorized grid features in a
    GridFeatureGroup. The communication is achieved by sampling features from
    one grid at the vertex locations of another grid, effectively sharing
    information across the different factorized representations.

    Mathematically, for a set of grid features :math:`\mathcal{G} = \{G_1, G_2, ..., G_n\}`,
    the communication for each :math:`G_i` is computed as:

    .. math::

        G_i(v) = G_i(v) \circ \sum_{j \neq i} G_j(v)

    where :math:`v` are the vertices of :math:`G_i` and :math:`\circ` is either
    element-wise sum or multiplication depending on ``communication_type``.

    Parameters
    ----------
    communication_type : Literal["sum", "mul"], optional, default="sum"
        Type of communication operation. ``"sum"`` adds sampled features,
        ``"mul"`` multiplies them element-wise.

    Forward
    -------
    grid_features_group : GridFeatureGroup
        Input group of grid features.

    Outputs
    -------
    GridFeatureGroup
        Grid features with inter-grid communication applied.

    Note
    ----
    This operation modifies the input GridFeatureGroup in-place for efficiency.
    """

    def __init__(self, communication_type: Literal["sum", "mul"] = "sum") -> None:
        super().__init__()
        self.communication_type = communication_type

    def forward(self, grid_features_group: GridFeatureGroup) -> GridFeatureGroup:
        r"""Apply inter-grid communication.

        Parameters
        ----------
        grid_features_group : GridFeatureGroup
            Input grid features group.

        Returns
        -------
        GridFeatureGroup
            Grid features with communication applied.
        """
        # Convert grid_features to b_c_x_y_z format for grid_sample
        orig_memory_formats = []
        for grid_features in grid_features_group:
            orig_memory_formats.append(grid_features.memory_format)
            grid_features.to(memory_format=GridFeaturesMemoryFormat.b_c_x_y_z)

        # Verify all grid features have the same channel size
        channel_size = grid_features_group[0].features.shape[0]
        for grid_features in grid_features_group:
            if grid_features.features.shape[0] != channel_size:
                raise ValueError(
                    f"Channel size mismatch: {grid_features.features.shape[0]} != {channel_size}"
                )

        # Store original features to avoid in-place modification during iteration
        orig_features = [
            torch.clone(grid_features.features) for grid_features in grid_features_group
        ]

        # Compute normalized vertex coordinates for grid_sample
        normalized_bxyzs = []
        with torch.no_grad():
            for i in range(len(grid_features_group)):
                vertices = grid_features_group[i].vertices

                # Handle strided vertices if resolution doesn't match feature shape
                if grid_features_group[i].resolution != orig_features[i].shape[2:]:
                    vertices = grid_features_group[i].strided_vertices(
                        orig_features[i].shape[2:]
                    )

                if vertices.ndim != 5:
                    raise ValueError(
                        f"Vertices must be BxHxWxDx3 format (5D), got {vertices.ndim}D"
                    )

                # Normalize coordinates to [-1, 1] for grid_sample
                bxyz = vertices.flatten(1, 3)
                bxyz_min = torch.min(bxyz, dim=1, keepdim=True)[0]
                bxyz_max = torch.max(bxyz, dim=1, keepdim=True)[0]
                normalized_bxyz = (bxyz - bxyz_min) / (bxyz_max - bxyz_min) * 2 - 1
                normalized_bxyzs.append(normalized_bxyz.view(vertices.shape))

        # Apply inter-grid communication: sample features from grid j at grid i's vertices
        for i in range(len(grid_features_group)):
            for j in range(len(grid_features_group)):
                if i == j:
                    continue

                # Sample features from grid j at grid i's vertex locations
                sampled_features = torch.nn.functional.grid_sample(
                    orig_features[j],  # (B, C, X, Y, Z)
                    normalized_bxyzs[i],  # (B, X, Y, Z, 3)
                    align_corners=True,
                )

                # Apply communication operation
                if self.communication_type == "sum":
                    grid_features_group[i].features += sampled_features
                elif self.communication_type == "mul":
                    grid_features_group[i].features *= sampled_features
                else:
                    raise NotImplementedError(
                        f"Unknown communication type: {self.communication_type}"
                    )

        # Convert back to original memory formats
        for i, grid_features in enumerate(grid_features_group):
            grid_features.to(memory_format=orig_memory_formats[i])

        return grid_features_group

class GridFeatureGroupIntraCommunications(nn.Module):
    r"""Multiple inter-grid communication operations.

    Extension of :class:`GridFeaturesGroupIntraCommunication` that supports
    multiple communication types. When multiple types are specified, the
    outputs are concatenated along the channel dimension.

    Parameters
    ----------
    communication_types : List[Literal["sum", "mul"]], optional, default=["sum"]
        List of communication types to apply.

    Forward
    -------
    grid_features_group : GridFeatureGroup
        Input group of grid features.

    Outputs
    -------
    GridFeatureGroup
        Grid features with all communication types applied and concatenated.

    See Also
    --------
    :class:`GridFeaturesGroupIntraCommunication`
    """

    def __init__(
        self, communication_types: List[Literal["sum", "mul"]] = ["sum"]
    ) -> None:
        super().__init__()
        self.intra_communications = nn.ModuleList()
        self.grid_cat = GridFeatureGroupCat()
        for communication_type in communication_types:
            self.intra_communications.append(
                GridFeaturesGroupIntraCommunication(
                    communication_type=communication_type
                )
            )

    def forward(self, grid_features_group: GridFeatureGroup) -> GridFeatureGroup:
        r"""Apply multiple communication operations.

        Parameters
        ----------
        grid_features_group : GridFeatureGroup
            Input grid features group.

        Returns
        -------
        GridFeatureGroup
            Grid features with communications applied.
        """
        if len(self.intra_communications) == 1:
            return self.intra_communications[0](grid_features_group)
        elif len(self.intra_communications) == 2:
            # Concatenate outputs from both communication types
            return self.grid_cat(
                self.intra_communications[0](grid_features_group),
                self.intra_communications[1](grid_features_group),
            )
        else:
            raise NotImplementedError(
                f"Only 1 or 2 communication types supported, got {len(self.intra_communications)}"
            )

class GridFeatureGroupConv2dNorm(nn.Module):
    r"""2D convolution with normalization for GridFeatureGroup.

    Applies a 2D convolution followed by normalization to each grid feature
    in the group independently.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    kernel_size : int
        Convolution kernel size.
    compressed_spatial_dims : Tuple[int]
        Compressed spatial dimension for each factorized grid.
    stride : int, optional, default=1
        Convolution stride.
    up_stride : int, optional, default=None
        Upsampling stride for transposed convolution.
    norm : nn.Module, optional, default=LayerNorm2d
        Normalization layer class.

    Forward
    -------
    grid_features_group : GridFeatureGroup
        Input group of grid features.

    Outputs
    -------
    GridFeatureGroup
        Processed grid features.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        compressed_spatial_dims: Tuple[int],
        stride: int = 1,
        up_stride: Optional[int] = None,
        norm: nn.Module = LayerNorm2d,
    ):
        super().__init__()
        self.convs = nn.ModuleList()
        for compressed_spatial_dim in compressed_spatial_dims:
            self.convs.append(
                nn.Sequential(
                    GridFeatureConv2d(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        kernel_size=kernel_size,
                        compressed_spatial_dim=compressed_spatial_dim,
                        stride=stride,
                        up_stride=up_stride,
                    ),
                    GridFeatureTransform(norm(out_channels * compressed_spatial_dim)),
                )
            )

    def forward(self, grid_features_group: GridFeatureGroup) -> GridFeatureGroup:
        r"""Apply convolution and normalization to each grid feature.

        Parameters
        ----------
        grid_features_group : GridFeatureGroup
            Input grid features group.

        Returns
        -------
        GridFeatureGroup
            Processed grid features.
        """
        if len(grid_features_group) != len(self.convs):
            raise ValueError(
                f"GridFeatureGroup size mismatch: {len(grid_features_group)} vs {len(self.convs)}"
            )
        grid_feats = []
        for grid_feat, conv in zip(grid_features_group, self.convs):
            grid_feats.append(conv(grid_feat))
        return GridFeatureGroup(grid_feats)

class GridFeatureGroupTransform(nn.Module):
    r"""Apply a transform to all grid features in a group.

    Parameters
    ----------
    transform : nn.Module
        Transform module to apply to feature tensors.
    in_place : bool, optional, default=True
        Whether to modify features in-place.

    Forward
    -------
    grid_feature_group : GridFeatureGroup
        Input group of grid features.

    Outputs
    -------
    GridFeatureGroup
        Transformed grid features.
    """

    def __init__(self, transform: nn.Module, in_place: bool = True) -> None:
        super().__init__()
        self.transform = transform
        self.in_place = in_place

    def forward(self, grid_feature_group: GridFeatureGroup) -> GridFeatureGroup:
        r"""Apply transform to each grid feature.

        Parameters
        ----------
        grid_feature_group : GridFeatureGroup
            Input grid features group.

        Returns
        -------
        GridFeatureGroup
            Transformed grid features.
        """
        if not self.in_place:
            grid_feature_group = GridFeatureGroup(
                [grid_feature.clone() for grid_feature in grid_feature_group]
            )
        for grid_feature in grid_feature_group:
            grid_feature.features = self.transform(grid_feature.features)
        return grid_feature_group

class GridFeatureConv2DBlocksAndIntraCommunication(nn.Module):
    r"""Combined convolution block with inter-grid communication.

    This is the core building block of the FIGConvNet architecture. It applies:

    1. Factorized 2D convolutions to each grid in the group
    2. Inter-grid communication to share information between factorized grids
    3. Optional channel projection if multiple communication types are used
    4. Non-linear activation

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    kernel_size : int
        Convolution kernel size.
    compressed_spatial_dims : Tuple[int]
        Compressed spatial dimension for each factorized grid.
    stride : int, optional, default=1
        Downsampling stride.
    up_stride : int, optional, default=None
        Upsampling stride for transposed convolution.
    communication_types : List[Literal["sum", "mul"]], optional, default=["sum"]
        Types of inter-grid communication.

    Forward
    -------
    grid_features_group : GridFeatureGroup
        Input group of grid features.

    Outputs
    -------
    GridFeatureGroup
        Processed grid features.

    Note
    ----
    This block implements the factorized implicit global convolution proposed
    in the FIGConvNet paper. The 2D convolutions operating on factorized grids
    are equivalent to 3D global convolutions along the compressed dimension.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        compressed_spatial_dims: Tuple[int],
        stride: int = 1,
        up_stride: Optional[int] = None,
        communication_types: List[Literal["sum", "mul"]] = ["sum"],
    ):
        super().__init__()

        # Create convolution blocks for each factorized grid
        self.convs = nn.ModuleList()
        for compressed_spatial_dim in compressed_spatial_dims:
            self.convs.append(
                GridFeatureConv2dBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    compressed_spatial_dim=compressed_spatial_dim,
                    stride=stride,
                    up_stride=up_stride,
                    apply_nonlinear_at_end=False,
                )
            )

        # Inter-grid communication module
        self.intra_communications = GridFeatureGroupIntraCommunications(
            communication_types=communication_types
        )

        # Channel projection if using multiple communication types
        if isinstance(communication_types, str):
            communication_types = [communication_types]
        if len(communication_types) > 1:
            self.proj = GridFeatureGroupConv2dNorm(
                in_channels=out_channels * len(communication_types),
                out_channels=out_channels,
                kernel_size=1,
                compressed_spatial_dims=compressed_spatial_dims,
            )
        else:
            self.proj = nn.Identity()

        # Non-linear activation
        self.nonlinear = GridFeatureGroupTransform(nn.GELU())

    def forward(self, grid_features_group: GridFeatureGroup) -> GridFeatureGroup:
        r"""Apply convolution, communication, and activation.

        Parameters
        ----------
        grid_features_group : GridFeatureGroup
            Input grid features group.

        Returns
        -------
        GridFeatureGroup
            Processed grid features.
        """
        if len(grid_features_group) != len(self.convs):
            raise ValueError(
                f"GridFeatureGroup size mismatch: {len(grid_features_group)} vs {len(self.convs)}"
            )

        # Apply 2D convolutions to each factorized grid
        grid_feats = []
        for grid_feat, conv in zip(grid_features_group, self.convs):
            grid_feats.append(conv(grid_feat))
        grid_features_group = GridFeatureGroup(grid_feats)

        # Apply inter-grid communication
        grid_features_group = self.intra_communications(grid_features_group)

        # Project channels if needed
        grid_features_group = self.proj(grid_features_group)

        # Apply non-linearity
        grid_features_group = self.nonlinear(grid_features_group)

        return grid_features_group

class GridFeatureGroupCat(nn.Module):
    r"""Concatenate two GridFeatureGroups along channel dimension.

    Parameters
    ----------
    None

    Forward
    -------
    group1 : GridFeatureGroup
        First group of grid features.
    group2 : GridFeatureGroup
        Second group of grid features.

    Outputs
    -------
    GridFeatureGroup
        Concatenated grid features.
    """

    def __init__(self):
        super().__init__()
        self.grid_cat = GridFeatureCat()

    def forward(
        self, group1: GridFeatureGroup, group2: GridFeatureGroup
    ) -> GridFeatureGroup:
        r"""Concatenate two grid feature groups.

        Parameters
        ----------
        group1 : GridFeatureGroup
            First group.
        group2 : GridFeatureGroup
            Second group.

        Returns
        -------
        GridFeatureGroup
            Concatenated group.
        """
        if len(group1) != len(group2):
            raise ValueError(
                f"GridFeatureGroup size mismatch: {len(group1)} vs {len(group2)}"
            )
        return GridFeatureGroup(
            [self.grid_cat(g1, g2) for g1, g2 in zip(group1, group2)]
        )


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        p = self.profile
        self.block = GridFeatureConv2DBlocksAndIntraCommunication(p['channels'],p['out_channels'],p['kernel'],(2,2,2),stride=p['stride'],up_stride=p['up_stride'],communication_types=['sum'])

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        grids = []
        for shape, layout, features in zip(self.profile['shapes'], self.profile['formats'], inputs):
            vertices = grid_init((1., 1., 1.), (0., 0., 0.), shape).unsqueeze(0).to(features)
            grid = GridFeatures(vertices, features)
            grid.to(memory_format=GridFeaturesMemoryFormat[layout])
            grids.append(grid)
        return tuple(grid.features for grid in self.block(GridFeatureGroup(grids)))
