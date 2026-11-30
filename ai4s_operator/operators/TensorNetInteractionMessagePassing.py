"""
TensorNetInteractionMessagePassing - TensorNet interaction message passing (pure-torch fallback).

From: [github](https://github.com/torchmd/torchmd-net) torchmdnet/models/tensornet.py:tensornet_interaction_message_passing

Core operation:
  1. Decompose A tensor to vector using skewtensor_to_vector
  2. Extract scalar, vector, and tensor factors from edge_attr_processed
  3. Perform scalar, vector, and tensor message passing separately
  4. Convert A_vec back to skew-symmetric tensor
  5. Return updated I, A, S

Notes:
  - Pure-torch fallback (no warp_ops)
  - Uses skewtensor_to_vector helper
  - All operations use torch.index_add for scattering
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def skewtensor_to_vector(tensor: torch.Tensor) :
    """Converts 3x3 skewtensor A to a vector.
    Input shape must be [N, 3, 3, F]
    Output shape is [N, 3, F]
    """
    tensor = tensor.flatten(1, 2)
    vector = 0.5 * torch.stack(
        (
            tensor[:, 7, :] - tensor[:, 5, :],
            tensor[:, 2, :] - tensor[:, 6, :],
            tensor[:, 3, :] - tensor[:, 1, :],
        ),
        dim=1,
    )
    return vector


def scalar_message_passing(
    edge_index: torch.Tensor,
    factor: torch.Tensor,
    tensor: torch.Tensor,
    natoms: int,
) :
    """Scalar message passing."""
    msg = factor * tensor.index_select(0, edge_index[1])  # [num_edges, hidden_channels]
    tensor_m = torch.zeros((natoms, tensor.shape[1]), device=tensor.device, dtype=tensor.dtype)
    tensor_m = tensor_m.index_add(0, edge_index[0], msg)
    return tensor_m


def vector_message_passing(
    edge_index: torch.Tensor,
    factor: torch.Tensor,
    tensor: torch.Tensor,
    natoms: int,
) :
    """Vector message passing."""
    msg = factor * tensor.index_select(
        0, edge_index[1]
    )  # [num_edges, 3, hidden_channels]
    tensor_m = torch.zeros(
        (natoms, tensor.shape[1], tensor.shape[2]), device=tensor.device, dtype=tensor.dtype
    )
    tensor_m = tensor_m.index_add(0, edge_index[0], msg)
    return tensor_m


def tensor_message_passing(
    edge_index: torch.Tensor,
    factor: torch.Tensor,
    tensor: torch.Tensor,
    natoms: int,
) :
    """Tensor message passing."""
    msg = factor * tensor.index_select(
        0, edge_index[1]
    )  # [num_edges, 3, 3, hidden_channels]
    tensor_m = torch.zeros(
        (natoms, tensor.shape[1], tensor.shape[2], tensor.shape[3]),
        device=tensor.device,
        dtype=tensor.dtype,
    )
    tensor_m = tensor_m.index_add(0, edge_index[0], msg)
    return tensor_m


def tensornet_interaction_message_passing(
    I: torch.Tensor,
    A: torch.Tensor,
    S: torch.Tensor,
    edge_attr_processed: torch.Tensor,
    edge_index: torch.Tensor,
    natoms: int,
) :
    """
    Functional core of TensorNet interaction message passing (pure-torch fallback).

    Args:
        I: Scalar features [num_atoms, hidden_channels]
        A: Skew-symmetric tensor features [num_atoms, 3, 3, hidden_channels]
        S: Symmetric traceless tensor features [num_atoms, 3, 3, hidden_channels]
        edge_attr_processed: Processed edge attributes [num_edges, 3, hidden_channels] (scalar, vector, tensor factors)
        edge_index: Edge indices [2, num_edges]
        natoms: Number of atoms

    Returns:
        I: Updated scalar features [num_atoms, hidden_channels]
        A: Updated skew-symmetric tensor features [num_atoms, 3, 3, hidden_channels]
        S: Updated symmetric traceless tensor features [num_atoms, 3, 3, hidden_channels]
    """
    # Convert A to vector for easier processing
    A_vec = skewtensor_to_vector(A)  # [num_atoms, 3, hidden_channels]

    # Extract factors from edge_attr_processed
    factor_scalar = edge_attr_processed[..., 0, :]  # [num_edges, hidden_channels]
    factor_vector = edge_attr_processed[..., 1, None, :]  # [num_edges, 1, hidden_channels]
    factor_tensor = edge_attr_processed[..., 2, None, None, :]  # [num_edges, 1, 1, hidden_channels]

    # Perform message passing for each component
    I = scalar_message_passing(
        edge_index, factor_scalar, I, natoms
    )  # [num_atoms, hidden_channels]
    A_vec = vector_message_passing(
        edge_index, factor_vector, A_vec, natoms
    )  # [num_atoms, 3, hidden_channels]
    S = tensor_message_passing(
        edge_index, factor_tensor, S, natoms
    )  # [num_atoms, 3, 3, hidden_channels]

    # Convert A_vec back to skew-symmetric tensor
    A = vector_to_skewtensor(A_vec)  # [num_atoms, 3, 3, hidden_channels]

    return I, A, S


# Helper function needed for skewtensor_to_vector
def vector_to_skewtensor(vector: torch.Tensor) :
    """Creates a skew-symmetric tensor from a vector.
    Input shape: [N, 3, F]
    Output shape: [N, 3, 3, F]
    """
    B, _, F = vector.shape
    zero = torch.zeros((B, F), device=vector.device, dtype=vector.dtype)
    tensor = torch.stack(
        (
            zero,
            -vector[..., 2, :],
            vector[..., 1, :],
            vector[..., 2, :],
            zero,
            -vector[..., 0, :],
            -vector[..., 1, :],
            vector[..., 0, :],
            zero,
        ),
        dim=1,
    )
    tensor = tensor.view(B, 3, 3, F)
    return tensor


# Hyperparameters & Data Generation
B = 64
H = 128



class Model(nn.Module):
    """Wrapper for testing. Delegates to tensornet_interaction_message_passing."""
    def __init__(self):
        super().__init__()

    def forward(self, I, A, S, edge_attr_processed, edge_index, natoms):
        return tensornet_interaction_message_passing(
            I, A, S, edge_attr_processed, edge_index, natoms
        )


def get_inputs():
    torch.manual_seed(42)
    N = B
    E = N * 32
    I = torch.randn(N, H)
    A = torch.randn(N, 3, 3, H)
    S = torch.randn(N, 3, 3, H)
    edge_attr_processed = torch.rand(E, 3, H)
    edge_index = torch.randint(0, N, (2, E), dtype=torch.long)
    natoms = N
    return [I, A, S, edge_attr_processed, edge_index, natoms]

def get_init_inputs():
    return []  # No init inputs for this function