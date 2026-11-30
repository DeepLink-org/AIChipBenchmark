"""
TensorNetEmbeddingMessagePassing - TensorNet embedding message passing (pure-torch fallback).

From: [github](https://github.com/torchmd/torchmd-net) torchmdnet/models/tensornet.py:tensornet_embedding_message_passing

Core operation:
  1. Decompose edge_attr_processed into Iij (scalar), Aij (vector), Sij (tensor)
  2. Compute outer product of normalized edge vectors for Sij
  3. Initialize source tensors for scalar, vector, and tensor features
  4. Scatter Iij, Aij, Sij to destination atoms using index_add
  5. Convert A_vec to skew-symmetric tensor and Sij to symmetric traceless tensor

Notes:
  - Pure-torch fallback (no warp_ops)
  - Uses vector_to_skewtensor and outer_to_symtensor helpers
  - All operations use torch.index_add for scattering
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _decompose_tensor(tensor: torch.Tensor) :
    """Full tensor decomposition into irreducible components.
    Input shape: [N, 3, 3, F]
    Returns: (I, A, S) where I is scalar, A is skew-symmetric, S is symmetric traceless
    """
    A = 0.5 * (tensor - tensor.transpose(1, 2))
    S = tensor - A
    I = (tensor.diagonal(dim1=1, dim2=2)).mean(-1)
    S = S - I_to_tensor(I)
    return I, A, S


def _compose_tensor(I: torch.Tensor, A: torch.Tensor, S: torch.Tensor) :
    """Compose tensor from irreducible components.
    Input shapes: I [N, F], A [N, 3, 3, F], S [N, 3, 3, F]
    Output shape: [N, 3, 3, F]
    """
    return I_to_tensor(I) + A + S


def I_to_tensor(I: torch.Tensor) :
    """Converts scalar to 3x3 I tensor with shape [N, 3, 3, F]"""
    return (
        I[:, None, None, :]
        * torch.eye(3, 3, device=I.device, dtype=I.dtype)[None, ..., None]
    )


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


def outer_to_symtensor(tensor: torch.Tensor) :
    """Creates a symmetric traceless tensor from the outer product tensor.
    Input shape: [N, 3, 3, F]
    Output shape: [N, 3, 3, F]
    """
    S = 0.5 * (tensor + tensor.transpose(1, 2))
    I = (tensor.diagonal(dim1=1, dim2=2)).mean(-1)
    S = S - I_to_tensor(I)
    return S


def tensornet_embedding_message_passing(
    edge_vec_norm: torch.Tensor,
    edge_attr_processed: torch.Tensor,
    edge_index: torch.Tensor,
    num_atoms: int,
) :
    """
    Functional core of TensorNet embedding message passing (pure-torch fallback).

    Args:
        edge_vec_norm: Normalized edge vectors [num_edges, 3]
        edge_attr_processed: Processed edge attributes [num_edges, 3, hidden_channels]
        edge_index: Edge indices [2, num_edges]
        num_atoms: Number of atoms

    Returns:
        I: Scalar features [num_atoms, hidden_channels]
        A: Skew-symmetric tensor features [num_atoms, 3, 3, hidden_channels]
        S: Symmetric traceless tensor features [num_atoms, 3, 3, hidden_channels]
    """
    E, _, F = edge_attr_processed.shape

    # Extract components from edge_attr_processed
    Iij = edge_attr_processed[:, 0, :]  # [num_edges, hidden_channels]
    Aij = edge_attr_processed[:, 1, None, :] * edge_vec_norm.unsqueeze(-1)  # [num_edges, 3, hidden_channels]
    _outer = torch.matmul(
        edge_vec_norm.unsqueeze(2), edge_vec_norm.unsqueeze(-2)
    )  # [num_edges, 3, 3]
    Sij = edge_attr_processed[:, 2, None, None, :] * _outer.unsqueeze(-1)  # [num_edges, 3, 3, hidden_channels]

    # Initialize source tensors for scattering
    source_scalar = torch.zeros(
        num_atoms, F, device=edge_attr_processed.device, dtype=Iij.dtype
    )
    source_vector = torch.zeros(
        num_atoms, 3, F, device=edge_attr_processed.device, dtype=Iij.dtype
    )
    source_tensor = torch.zeros(
        num_atoms, 3, 3, F, device=edge_attr_processed.device, dtype=Iij.dtype
    )

    # Scatter using index_add
    I = source_scalar.index_add(
        dim=0, index=edge_index[0], source=Iij
    )  # [num_atoms, hidden_channels]
    A_vec = source_vector.index_add(
        dim=0, index=edge_index[0], source=Aij
    )  # [num_atoms, 3, hidden_channels]
    S = source_tensor.index_add(
        dim=0, index=edge_index[0], source=Sij
    )  # [num_atoms, 3, 3, hidden_channels]

    # Convert A_vec to skew-symmetric tensor and Sij to symmetric traceless tensor
    A = vector_to_skewtensor(A_vec)  # [num_atoms, 3, 3, hidden_channels]
    S = outer_to_symtensor(S)  # [num_atoms, 3, 3, hidden_channels]

    return I, A, S


# Hyperparameters & Data Generation
B = 64
H = 128
num_rbf = 32



class Model(nn.Module):
    """Wrapper for testing. Delegates to tensornet_embedding_message_passing."""
    def __init__(self):
        super().__init__()

    def forward(self, edge_vec_norm, edge_attr_processed, edge_index, num_atoms):
        return tensornet_embedding_message_passing(
            edge_vec_norm, edge_attr_processed, edge_index, num_atoms
        )


def get_inputs():
    torch.manual_seed(42)
    N = B
    E = N * 32
    edge_vec_norm = torch.randn(E, 3)
    edge_attr_processed = torch.rand(E, 3, H)
    edge_index = torch.randint(0, N, (2, E), dtype=torch.long)
    num_atoms = N
    return [edge_vec_norm, edge_attr_processed, edge_index, num_atoms]

def get_init_inputs():
    return []  # No init inputs for this function