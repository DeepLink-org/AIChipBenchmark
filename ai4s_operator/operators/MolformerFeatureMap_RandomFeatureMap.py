"""
MolformerFeatureMap - random feature map for linear attention in MoLFormer.

Source: ibm-research/MoLFormer-XL
  modeling_molformer.py:126-160 (MolformerFeatureMap class)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MolformerFeatureMap(nn.Module):
    """Random feature map for generalized random Fourier features in linear attention."""

    def __init__(self, hidden_size=768, num_heads=12, num_random_features=64):
        super().__init__()
        self.query_size = hidden_size // num_heads
        self.num_components = num_random_features

        self.orthogonal_random_weights()

        self.kernel = F.gelu  # Use GELU as default activation
        self.deterministic = False

    def orthogonal_random_weights(self, device=None):
        """Generate orthogonal random weights using QR decomposition."""
        if device is None:
            device = torch.device('cpu')

        # forward() redraws these weights on every call, so the draw must keep the
        # dtype of the buffer it replaces. torch.randn defaults to float32, which
        # would downgrade a float64 buffer and make the following matmul fail with
        # "expected m1 and m2 to have the same dtype, but got: double != float".
        dtype = self.weight.dtype if hasattr(self, "weight") else torch.get_default_dtype()

        # make sure query size evenly divides feature size (round up)
        num_batches = math.ceil(self.query_size / self.query_size)

        def orthogonal_batch(size):
            block = torch.randn(size, size, device=device, dtype=dtype)
            norms = torch.linalg.norm(block, dim=1).unsqueeze(0)
            Q, _ = torch.linalg.qr(block)
            return Q * norms

        random_weights = torch.cat([orthogonal_batch(self.query_size) for _ in range(num_batches)], dim=1)
        random_weights = random_weights[:, : self.num_components]
        self.register_buffer("weight", random_weights)

    def forward(self, query, key, redraw=True):
        """Apply random feature map to query and key."""
        if (not self.deterministic or self.training) and redraw is not False:
            self.orthogonal_random_weights(query.device)
        
        # generalized random fourier features
        query = torch.matmul(query, self.weight)
        key = torch.matmul(key, self.weight)
        return self.kernel(query), self.kernel(key)


class Model(MolformerFeatureMap):
    pass


def get_inputs():
    torch.manual_seed(42)
    batch, heads, seq_len, head_dim = 2, 12, 32, 64
    query = torch.randn(batch, heads, seq_len, head_dim)
    key = torch.randn(batch, heads, seq_len, head_dim)
    return [query, key]


def get_init_inputs():
    return []
