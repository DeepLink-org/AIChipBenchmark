"""
GatedEquivariantBlock - Gated Equivariant Block for message passing.

From: [github](https://github.com/torchmd/torchmd-net) torchmdnet/models/utils.py:GatedEquivariantBlock

Core operation:
  1. Project vector features to vec1 (norm) and vec2 (linear)
  2. Normalize vec1 by taking norm and detaching zero entries
  3. Concatenate scalar features with vec1 norm
  4. MLP on concatenated features to produce (x_new, v_gate)
  5. Split output into x_new and v_gate
  6. Apply gate: v = v_gate * vec2, x = x_new with SiLU activation
  7. Return updated scalar and vector features

Notes:
  - Uses torch.norm for vector norm computation
  - SiLU activation for gating mechanism (GLU-style)
  - Handles zero-vector atoms by detaching their norm (no gradient)
  - All parameters are explicit in functional core
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def gated_equivariant_block_forward(
    x: torch.Tensor,
    v: torch.Tensor,
    vec1_proj_weight: torch.Tensor,
    vec2_proj_weight: torch.Tensor,
    mlp_weight1: torch.Tensor,
    mlp_bias1: torch.Tensor,
    mlp_weight2: torch.Tensor,
    mlp_bias2: torch.Tensor,
    activation_fn: nn.Module = nn.SiLU(),
    scalar_activation: bool = False,
) :
    """
    Functional core of GatedEquivariantBlock.

    Args:
        x: Scalar features [N, in_channels]
        v: Vector features [N, 3, in_channels]
        vec1_proj_weight: Vector-to-norm projection [in_channels, in_channels] (no bias)
        vec2_proj_weight: Vector projection [in_channels, out_channels] (no bias)
        mlp_weight1/bias1: First MLP layer [2*in_channels, 2*out_channels]
        mlp_weight2/bias2: Second MLP layer [2*out_channels, 2*out_channels]
        activation_fn: Activation function (SiLU)
        scalar_activation: Whether to apply activation to scalar output

    Returns:
        x_out: Updated scalar features [N, out_channels]
        v_out: Updated vector features [N, 3, out_channels]
    """
    N = x.size(0)

    # Project vector features to vec1 (for norm) and vec2 (for update)
    vec1_buffer = F.linear(v.view(-1, v.size(-1)), vec1_proj_weight)  # [N*3, in_channels]

    # Compute norm of vec1 and handle zero vectors
    vec1 = torch.zeros(N, v.size(2), device=vec1_buffer.device, dtype=vec1_buffer.dtype)
    vec1_reshaped = vec1_buffer.view(N, 3, -1)
    vec1_norm = torch.norm(vec1_reshaped, dim=-2)  # [N, in_channels]
    mask = (vec1_reshaped != 0).view(N, -1).any(dim=1)
    vec1[mask] = vec1_norm[mask]

    # Project vec2
    vec2 = F.linear(v.view(-1, v.size(-1)), vec2_proj_weight).view(N, 3, -1)  # [N, 3, out_channels]

    # Concatenate x with vec1 norm
    x_cat = torch.cat([x, vec1], dim=-1)  # [N, in_channels + in_channels] = [N, 2*in_channels]

    # MLP on concatenated features
    mlp_out = F.linear(x_cat, mlp_weight1, mlp_bias1)  # [N, 2*out_channels]
    mlp_out = activation_fn(mlp_out)
    mlp_out = F.linear(mlp_out, mlp_weight2, mlp_bias2)  # [N, 2*out_channels]

    # Split into x_new and v_gate (split mlp output into two halves of out_channels)
    x_new, v_gate = torch.split(mlp_out, mlp_out.size(-1) // 2, dim=-1)

    # Gate mechanism: v = v_gate * vec2 (broadcast over vector dimension)
    # v_gate is [N, out_channels], vec2 is [N, 3, out_channels]
    v_out = v_gate.view(N, 1, -1) * vec2  # [N, 3, out_channels]

    # Apply activation to scalar output if requested
    if scalar_activation:
        x_new = activation_fn(x_new)

    return x_new, v_out


class Model(nn.Module):
    r"""Gated Equivariant Block as defined in Schütt et al. (2021):
    Equivariant message passing for the prediction of tensorial properties and molecular spectra.
    """

    def __init__(
        self,
        hidden_channels: int,
        out_channels: int,
        intermediate_channels = None,
        activation: str = "silu",
        scalar_activation: bool = False,
        dtype: torch.dtype = torch.float,
    ):
        super(Model, self).__init__()
        self.out_channels = out_channels

        if intermediate_channels is None:
            intermediate_channels = hidden_channels

        self.vec1_proj = nn.Linear(
            hidden_channels, hidden_channels, bias=False, dtype=dtype
        )
        self.vec2_proj = nn.Linear(
            hidden_channels, out_channels, bias=False, dtype=dtype
        )

        # MLP (matches source MLP(num_hidden_layers=0)): Linear(2*hidden, intermediate) -> act -> Linear(intermediate, 2*out)
        self.update_net = nn.Sequential(
            nn.Linear(hidden_channels * 2, intermediate_channels, dtype=dtype),
            {"silu": nn.SiLU, "gelu": nn.GELU, "mish": nn.Mish}[activation](),
            nn.Linear(intermediate_channels, out_channels * 2, dtype=dtype),
        )

        self.act = nn.SiLU() if scalar_activation else None

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.vec1_proj.weight)
        nn.init.xavier_uniform_(self.vec2_proj.weight)
        for layer in self.update_net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                layer.bias.data.fill_(0)

    def forward(self, x: torch.Tensor, v: torch.Tensor) :
        """
        Args:
            x: Scalar features [N, hidden_channels]
            v: Vector features [N, 3, hidden_channels]

        Returns:
            x_out: Updated scalar features [N, out_channels]
            v_out: Updated vector features [N, 3, out_channels]
        """
        return gated_equivariant_block_forward(
            x, v,
            self.vec1_proj.weight, self.vec2_proj.weight,
            self.update_net[0].weight, self.update_net[0].bias,
            self.update_net[2].weight, self.update_net[2].bias,
            self.update_net[1],  # activation function
            self.act is not None,
        )

    def __repr__(self):
        return f"Model(hidden_channels={self.vec1_proj.in_features}, out_channels={self.out_channels})"


# Hyperparameters & Data Generation
B = 64
H = 128
out_channels = 128

def get_inputs():
    torch.manual_seed(42)
    N = B
    x = torch.randn(N, H)
    v = torch.randn(N, 3, H)
    return [x, v]

def get_init_inputs():
    return [H, out_channels, None, "silu", False, torch.float]