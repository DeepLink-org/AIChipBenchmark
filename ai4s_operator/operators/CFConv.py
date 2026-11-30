"""
CFConv - Continuous-filter convolution layer for Graph Network.

From: [github](https://github.com/torchmd/torchmd-net) torchmdnet/models/torchmd_gn.py:CFConv

Core operation:
  1. Compute cosine cutoff on edge distances
  2. Project RBF features with MLP, multiply by cutoff
  3. Linear project input features
  4. Gather neighbor features and multiply by filtered RBF
  5. Scatter aggregated messages to destination atoms
  6. Final linear projection to output

Notes:
  - Uses torch.index_add for scatter operation (replaces torch_scatter)
  - Aggregation can be 'add', 'mean', or 'max' (source uses 'add')
  - All parameters are explicit in functional core
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

def cosine_cutoff(distances: torch.Tensor, cutoff_lower: float = 0.0, cutoff_upper: float = 5.0) :
    """Cosine cutoff function."""
    if cutoff_lower > 0:
        cutoffs = 0.5 * (
            torch.cos(
                torch.pi * (
                    2 * (distances - cutoff_lower) / (cutoff_upper - cutoff_lower) + 1.0
                )
            )
            + 1.0
        )
        cutoffs = cutoffs * (distances < cutoff_upper)
        cutoffs = cutoffs * (distances > cutoff_lower)
    else:
        cutoffs = 0.5 * (torch.cos(distances * torch.pi / cutoff_upper) + 1.0)
        cutoffs = cutoffs * (distances < cutoff_upper)
    return cutoffs


def cf_conv_forward(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    edge_attr: torch.Tensor,
    lin1_weight: torch.Tensor,
    lin2_weight: torch.Tensor,
    mlp_weight1: torch.Tensor,
    mlp_bias1: torch.Tensor,
    mlp_weight2: torch.Tensor,
    mlp_bias2: torch.Tensor,
    mlp_activation: nn.Module,
    lin1_bias = None,
    lin2_bias = None,
    n_atoms = None,
    cutoff_lower: float = 0.0,
    cutoff_upper: float = 5.0,
    aggr: str = "add",
) :
    """
    Functional core of CFConv.

    Args:
        x: Input features [N, in_channels]
        edge_index: Edge indices [2, num_edges]
        edge_weight: Edge distances [num_edges]
        edge_attr: RBF edge features [num_edges, num_rbf]
        lin1_weight: First linear layer weights [in_channels, num_filters]
        lin2_weight: Second linear layer weights [num_filters, out_channels]
        mlp_weight1: First MLP layer weights [num_rbf, num_filters]
        mlp_bias1: First MLP layer biases [num_filters]
        mlp_weight2: Second MLP layer weights [num_filters, num_filters]
        mlp_bias2: Second MLP layer biases [num_filters]
        mlp_activation: Activation function (SiLU)
        lin1_bias: First linear layer biases (default: None)
        lin2_bias: Second linear layer biases (default: None)
        n_atoms: Number of atoms (for scatter dim_size)
        cutoff_lower/cutoff_upper: Distance cutoff bounds
        aggr: Aggregation method ('add', 'mean', 'max')

    Returns:
        x_out: Output features [N, out_channels]
    """
    N = x.size(0) if n_atoms is None else n_atoms
    E = edge_weight.size(0)

    # Compute cosine cutoff
    C = cosine_cutoff(edge_weight, cutoff_lower, cutoff_upper)  # [E]

    # MLP on RBF features
    mlp_out = F.linear(edge_attr, mlp_weight1, mlp_bias1)  # [E, num_filters]
    mlp_out = mlp_activation(mlp_out)
    mlp_out = F.linear(mlp_out, mlp_weight2, mlp_bias2)  # [E, num_filters]

    # Apply cutoff
    W = mlp_out * C.view(-1, 1)  # [E, num_filters]

    # Linear project input features
    x_lin = F.linear(x, lin1_weight, lin1_bias)  # [N, num_filters]

    # Gather neighbor features (source atoms)
    x_src = x_lin.index_select(0, edge_index[1])  # [E, num_filters]

    # Message: filtered RBF * neighbor features
    msg = W * x_src  # [E, num_filters]

    # Scatter aggregated messages to destination atoms
    if aggr == "add":
        x_out = torch.zeros(N, x_lin.size(1), dtype=x_lin.dtype, device=x_lin.device)
        x_out = x_out.index_add(0, edge_index[0], msg)  # [N, num_filters]
    elif aggr == "mean":
        # Compute degree for mean aggregation
        deg = torch.zeros(N, dtype=msg.dtype, device=msg.device)
        deg.index_add_(0, edge_index[0], torch.ones(E, dtype=deg.dtype, device=deg.device))
        deg = torch.clamp(deg, min=1)
        x_out = torch.zeros(N, x_lin.size(1), dtype=x_lin.dtype, device=x_lin.device)
        x_out = x_out.index_add(0, edge_index[0], msg)
        x_out = x_out / deg.view(-1, 1)
    elif aggr == "max":
        # Max aggregation - source scatter maps "max" -> "amax" (torch.scatter_reduce)
        index_b = edge_index[0].view(-1, 1).expand_as(msg)
        x_out = torch.zeros(N, x_lin.size(1), dtype=x_lin.dtype, device=x_lin.device)
        x_out.scatter_reduce_(0, index_b, msg, reduce="amax")
    else:  # default 'add'
        x_out = torch.zeros(N, x_lin.size(1), dtype=x_lin.dtype, device=x_lin.device)
        x_out = x_out.index_add(0, edge_index[0], msg)

    # Final linear projection
    x_out = F.linear(x_out, lin2_weight, lin2_bias)  # [N, out_channels]

    return x_out


class Model(nn.Module):
    r"""Continuous-filter convolution layer for the TorchMD Graph Network architecture.

    From: Machine learning coarse-grained potentials of protein thermodynamics; M. Majewski et al. Nature Communications (2023)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_filters: int,
        net: nn.Module,
        cutoff_lower: float,
        cutoff_upper: float,
        aggr: str = "add",
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.lin1 = nn.Linear(in_channels, num_filters, bias=False, dtype=dtype)
        self.lin2 = nn.Linear(num_filters, out_channels, bias=True, dtype=dtype)
        self.net = net  # MLP for RBF filtering
        self.cutoff_lower = cutoff_lower
        self.cutoff_upper = cutoff_upper
        self.aggr = aggr

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin1.weight)
        nn.init.xavier_uniform_(self.lin2.weight)
        self.lin2.bias.data.fill_(0)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_attr: torch.Tensor,
        n_atoms = None,
    ) :
        """
        Args:
            x: Input features [N, in_channels]
            edge_index: Edge indices [2, num_edges]
            edge_weight: Edge distances [num_edges]
            edge_attr: RBF edge features [num_edges, num_rbf]
            n_atoms: Number of atoms (for scatter dim_size)

        Returns:
            x_out: Output features [N, out_channels]
        """
        # Extract MLP weights from net (sequential with Linear-Act-Linear)
        if hasattr(self.net, 'sequential'):
            mlp_weight1 = self.net[0].weight
            mlp_bias1 = self.net[0].bias
            mlp_activation = self.net[1]
            mlp_weight2 = self.net[2].weight
            mlp_bias2 = self.net[2].bias
        else:
            # Assume net is Sequential: Linear -> Act -> Linear
            mlp_weight1 = self.net[0].weight
            mlp_bias1 = self.net[0].bias
            mlp_activation = self.net[1]
            mlp_weight2 = self.net[2].weight
            mlp_bias2 = self.net[2].bias

        return cf_conv_forward(
            x, edge_index, edge_weight, edge_attr,
            self.lin1.weight, self.lin2.weight,  # lin1_weight, lin2_weight
            mlp_weight1, mlp_bias1, mlp_weight2, mlp_bias2,  # mlp params
            mlp_activation,
            self.lin1.bias, self.lin2.bias,  # lin1_bias, lin2_bias
            n_atoms,
            self.cutoff_lower, self.cutoff_upper,
            self.aggr,
        )

    def __repr__(self):
        return f"Model(in_channels={self.lin1.in_features}, out_channels={self.lin2.out_features}, num_filters={self.lin1.out_features})"


# Hyperparameters & Data Generation
B = 64
H = 128
num_filters = 128
num_rbf = 50

def get_inputs():
    torch.manual_seed(42)
    N = B
    E = N * 32
    x = torch.randn(N, H)
    edge_index = torch.randint(0, N, (2, E), dtype=torch.long)
    edge_weight = torch.rand(E) * 4.0 + 0.5
    edge_attr = torch.rand(E, num_rbf)
    n_atoms = N
    return [x, edge_index, edge_weight, edge_attr, n_atoms]

def get_init_inputs():
    return [H, H, num_filters, nn.Sequential(nn.Linear(num_rbf, num_filters), nn.SiLU(), nn.Linear(num_filters, num_filters)), 0.0, 5.0, "add", torch.float32]