"""
EquivariantMultiHeadAttention - Equivariant multi-head attention layer for molecular potentials.

From: [github](https://github.com/torchmd/torchmd-net) torchmdnet/models/torchmd_et.py:EquivariantMultiHeadAttention

Core operation:
  1. LayerNorm on input features x
  2. Project x to q, k, v vectors (v has 3x hidden channels for scalar+vector)
  3. Project vec to vec1, vec2, vec3 components
  4. Compute attention: (q_i * k_j) * dk activation * cosine_cutoff
  5. Apply vector pathway: v_j * dv activation, split into components
  6. Message: x = x * attn, vec = vec_j * vec1 + vec2 * d_ij
  7. Scatter aggregate over edges
  8. Final projection and output: dx = vec_dot * o2 + o3, dvec = vec3 * o1 + vec

Notes:
  - Uses torch.scatter_reduce for aggregation (replaces torch_scatter.scatter)
  - Replaces warp_ops optimized path with pure-torch fallback
  - All parameters are explicit in functional core
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _broadcast(src: torch.Tensor, other: torch.Tensor, dim: int):
    """Broadcasts src to the shape of other along the given dimension."""
    if dim < 0:
        dim = other.dim() + dim
    if src.dim() == 1:
        for _ in range(0, dim):
            src = src.unsqueeze(0)
    for _ in range(src.dim(), other.dim()):
        src = src.unsqueeze(-1)
    src = src.expand(other.size())
    return src


def scatter(src: torch.Tensor, index: torch.Tensor, dim: int = 0, dim_size = None, reduce: str = "sum") :
    """Wrapper around torch.scatter_reduce using torch operations."""
    if dim_size is None:
        dim_size = int(index.max().item()) + 1 if index.numel() > 0 else 0
    operation_dict = {
        "add": "sum",
        "sum": "sum",
        "mul": "prod",
        "mean": "mean",
        "min": "amin",
        "max": "amax",
    }
    reduce_op = operation_dict.get(reduce, "sum")
    # Broadcast index to match src shape along the other dimensions
    if src.dim() > 1:
        index = _broadcast(index, src, dim)
    size = list(src.size())
    if dim_size is not None:
        size[dim] = dim_size
    elif index.numel() == 0:
        size[dim] = 0
    else:
        size[dim] = int(index.max()) + 1
    out = torch.zeros(size, dtype=src.dtype, device=src.device)
    # Use torch.scatter_reduce for the reduce operation
    if reduce_op == "sum":
        out = out.scatter_reduce(dim, index, src, reduce="sum")
    elif reduce_op == "prod":
        out = out.scatter_reduce(dim, index, src, reduce="prod")
    elif reduce_op == "mean":
        out = out.scatter_reduce(dim, index, src, reduce="mean")
    elif reduce_op == "amin":
        out = out.scatter_reduce(dim, index, src, reduce="min")
    elif reduce_op == "amax":
        out = out.scatter_reduce(dim, index, src, reduce="max")
    return out


class CosineCutoff(nn.Module):
    """Cosine cutoff function used by torchmd-net's equivariant attention."""

    def __init__(self, cutoff_lower: float = 0.0, cutoff_upper: float = 5.0):
        super().__init__()
        self.cutoff_lower = cutoff_lower
        self.cutoff_upper = cutoff_upper

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        if self.cutoff_lower > 0:
            cutoffs = 0.5 * (
                torch.cos(
                    torch.pi
                    * (
                        2
                        * (distances - self.cutoff_lower)
                        / (self.cutoff_upper - self.cutoff_lower)
                        + 1.0
                    )
                )
                + 1.0
            )
            # remove contributions below the cutoff radius
            cutoffs = cutoffs * (distances < self.cutoff_upper)
            cutoffs = cutoffs * (distances > self.cutoff_lower)
            return cutoffs
        else:
            cutoffs = 0.5 * (torch.cos(distances * torch.pi / self.cutoff_upper) + 1.0)
            # remove contributions beyond the cutoff radius
            cutoffs = cutoffs * (distances < self.cutoff_upper)
            return cutoffs


def equivariant_multi_head_attention_forward(
    x: torch.Tensor,
    vec: torch.Tensor,
    edge_index: torch.Tensor,
    r_ij: torch.Tensor,
    f_ij: torch.Tensor,
    d_ij: torch.Tensor,
    q_proj_weight: torch.Tensor,
    q_proj_bias: torch.Tensor,
    k_proj_weight: torch.Tensor,
    k_proj_bias: torch.Tensor,
    v_proj_weight: torch.Tensor,
    v_proj_bias: torch.Tensor,
    o_proj_weight: torch.Tensor,
    o_proj_bias: torch.Tensor,
    vec_proj_weight: torch.Tensor,
    dk_proj_weight = None,
    dk_proj_bias = None,
    dv_proj_weight = None,
    dv_proj_bias = None,
    layernorm_weight = None,
    layernorm_bias = None,
    layernorm_eps: float = 1e-5,
    num_heads: int = 8,
    hidden_channels: int = 128,
    head_dim = None,
    cutoff: torch.Tensor = None,
    activation_fn: nn.Module = nn.SiLU(),
    attn_activation_fn: nn.Module = nn.SiLU(),
    vector_cutoff: bool = False,
) :
    """
    Functional core of EquivariantMultiHeadAttention.

    Args:
        x: Input node features [N, hidden_channels]
        vec: Input vector features [N, 3, hidden_channels]
        edge_index: Edge indices [2, num_edges]
        r_ij: Edge distances [num_edges]
        f_ij: RBF edge features [num_edges, num_rbf]
        d_ij: Normalized edge vectors [num_edges, 3]
        q_proj_weight/q_proj_bias: Query projection weights/bias
        k_proj_weight/k_proj_bias: Key projection weights/bias
        v_proj_weight/v_proj_bias: Value projection weights/bias (3x hidden)
        o_proj_weight/o_proj_bias: Output projection weights/bias (3x hidden)
        vec_proj_weight: Vector projection weights [3*hidden, hidden] (no bias)
        dk_proj_weight/dk_proj_bias key distance projection
        dv_proj_weight/dv_proj_bias value distance projection
        layernorm_weight/layernorm_bias: LayerNorm parameters
        layernorm_eps: LayerNorm epsilon
        num_heads: Number of attention heads
        head_dim: Dimension per head (default: hidden_channels // num_heads)
        cutoff: Cosine cutoff values [num_edges, 1]
        activation_fn: Activation for dk/dv projections (SiLU)
        attn_activation_fn: Activation for attention (SiLU)
        vector_cutoff: Whether to apply cutoff to vector features

    Returns:
        dx: Scalar feature update [N, hidden_channels]
        dvec: Vector feature update [N, 3, hidden_channels]
    """
    if head_dim is None:
        head_dim = hidden_channels // num_heads

    N = x.size(0)
    E = r_ij.size(0)

    # LayerNorm on x
    if layernorm_weight is not None:
        x_norm = F.layer_norm(x, [x.size(-1)], layernorm_weight, layernorm_bias, layernorm_eps)
    else:
        x_norm = F.layer_norm(x, [x.size(-1)], eps=layernorm_eps)

    # Project x to q, k, v
    q = F.linear(x_norm, q_proj_weight, q_proj_bias).reshape(N, num_heads, head_dim)
    k = F.linear(x_norm, k_proj_weight, k_proj_bias).reshape(N, num_heads, head_dim)
    v = F.linear(x_norm, v_proj_weight, v_proj_bias).reshape(N, num_heads, head_dim * 3)

    # Project vec to vec1, vec2, vec3
    vec_proj_out = F.linear(vec.view(-1, hidden_channels), vec_proj_weight)
    vec_proj_out = vec_proj_out.view(N, 3, 3 * hidden_channels)
    vec1, vec2, vec3 = torch.split(vec_proj_out, hidden_channels, dim=-1)
    vec = vec.view(N, 3, num_heads, head_dim)

    # vec_dot = (vec1 * vec2).sum(dim=1) -> [N, hidden_channels]
    vec_dot = (vec1 * vec2).sum(dim=1)

    # dk and dv projections
    dk = None
    if dk_proj_weight is not None:
        dk = activation_fn(F.linear(f_ij, dk_proj_weight, dk_proj_bias)).reshape(E, num_heads, head_dim)

    dv = None
    if dv_proj_weight is not None:
        dv = activation_fn(F.linear(f_ij, dv_proj_weight, dv_proj_bias)).reshape(E, num_heads, head_dim * 3)

    # Gather neighbor features
    i = edge_index[0]  # destination node (aggregation target)
    j = edge_index[1]  # source node (neighbor)

    q_i = q.index_select(0, i)  # [E, num_heads, head_dim]  -- query at destination
    k_j = k.index_select(0, j)  # [E, num_heads, head_dim]
    v_j = v.index_select(0, j)  # [E, num_heads, head_dim*3]
    vec_j = vec.index_select(0, j)  # [E, 3, num_heads, head_dim]

    # Attention computation
    if dk is None:
        attn = (q_i * k_j).sum(dim=-1)  # [E, num_heads]
    else:
        attn = (q_i * k_j * dk).sum(dim=-1)  # [E, num_heads]

    # Apply activation and cutoff
    attn = attn_activation_fn(attn)
    if cutoff is not None:
        attn = attn * cutoff  # [E, num_heads]

    if vector_cutoff:
        v_j = v_j * cutoff.unsqueeze(2)

    if dv is not None:
        v_j = v_j * dv  # [E, num_heads, head_dim*3]

    # Split v_j into scalar and vector parts
    x_v, vec1_v, vec2_v = torch.split(v_j, head_dim, dim=2)  # x_v: [E, num_heads, head_dim], vec1_v: [E, num_heads, head_dim], vec2_v: [E, num_heads, head_dim]

    # Update scalar features
    x_v = x_v * attn.unsqueeze(2)  # [E, num_heads, head_dim]

    # Update vector features
    vec = vec_j * vec1_v.unsqueeze(1) + vec2_v.unsqueeze(1) * d_ij.view(E, 3, 1, 1)  # [E, 3, num_heads, head_dim]

    # Aggregate (scatter) back to nodes
    index = i  # destination nodes
    x_aggregated = scatter(x_v, index, dim=0, dim_size=N, reduce="sum")  # [N, num_heads, head_dim]
    vec_aggregated = scatter(vec, index, dim=0, dim_size=N, reduce="sum")  # [N, 3, num_heads, head_dim]

    # Reshape back
    x_aggregated = x_aggregated.reshape(N, hidden_channels)
    vec_aggregated = vec_aggregated.reshape(N, 3, hidden_channels)

    # Output projection
    o_out = F.linear(x_aggregated, o_proj_weight, o_proj_bias)  # [N, 3*hidden]
    o1, o2, o3 = torch.split(o_out, hidden_channels, dim=1)

    # Compute dx and dvec
    dx = vec_dot * o2 + o3  # [N, hidden]
    dvec = vec3 * o1.unsqueeze(1) + vec_aggregated  # [N, 3, hidden]

    return dx, dvec


class Model(nn.Module):
    r"""Equivariant multi-head attention layer.

    From: Equivariant Transformers for Neural Network based Molecular Potentials; P. Tholke and G. de Fabritiis. ICLR 2022.
    """

    def __init__(
        self,
        hidden_channels: int,
        num_rbf: int,
        distance_influence: str,
        num_heads: int,
        activation: nn.Module,
        attn_activation: nn.Module,
        cutoff_lower: float,
        cutoff_upper: float,
        vector_cutoff: bool = False,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        assert hidden_channels % num_heads == 0, (
            f"The number of hidden channels ({hidden_channels}) "
            f"must be evenly divisible by the number of "
            f"attention heads ({num_heads})"
        )

        self.distance_influence = distance_influence
        self.num_heads = num_heads
        self.hidden_channels = hidden_channels
        self.head_dim = hidden_channels // num_heads
        self.vector_cutoff = vector_cutoff

        self.layernorm = nn.LayerNorm(hidden_channels, dtype=dtype)
        self.act = activation() if isinstance(activation, type) else activation
        self.attn_activation = attn_activation() if isinstance(attn_activation, type) else attn_activation
        self.cutoff_fn = CosineCutoff(cutoff_lower, cutoff_upper)

        self.q_proj = nn.Linear(hidden_channels, hidden_channels, dtype=dtype)
        self.k_proj = nn.Linear(hidden_channels, hidden_channels, dtype=dtype)
        self.v_proj = nn.Linear(hidden_channels, hidden_channels * 3, dtype=dtype)
        self.o_proj = nn.Linear(hidden_channels, hidden_channels * 3, dtype=dtype)

        self.vec_proj = nn.Linear(
            hidden_channels, hidden_channels * 3, bias=False, dtype=dtype
        )

        self.dk_proj = None
        if distance_influence in ["keys", "both"]:
            self.dk_proj = nn.Linear(num_rbf, hidden_channels, dtype=dtype)

        self.dv_proj = None
        if distance_influence in ["values", "both"]:
            self.dv_proj = nn.Linear(num_rbf, hidden_channels * 3, dtype=dtype)

        self.reset_parameters()

    def reset_parameters(self):
        self.layernorm.reset_parameters()
        nn.init.xavier_uniform_(self.q_proj.weight)
        self.q_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.k_proj.weight)
        self.k_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.v_proj.weight)
        self.v_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.o_proj.weight)
        self.o_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.vec_proj.weight)
        if self.dk_proj:
            nn.init.xavier_uniform_(self.dk_proj.weight)
            self.dk_proj.bias.data.fill_(0)
        if self.dv_proj:
            nn.init.xavier_uniform_(self.dv_proj.weight)
            self.dv_proj.bias.data.fill_(0)

    def forward(self, x: torch.Tensor, vec: torch.Tensor, edge_index: torch.Tensor, r_ij: torch.Tensor, f_ij: torch.Tensor, d_ij: torch.Tensor) :
        """
        Args:
            x: Node features [N, hidden_channels]
            vec: Vector features [N, 3, hidden_channels]
            edge_index: Edge indices [2, num_edges]
            r_ij: Edge distances [num_edges]
            f_ij: RBF edge features [num_edges, num_rbf]
            d_ij: Normalized edge vectors [num_edges, 3]

        Returns:
            dx: Scalar feature update [N, hidden_channels]
            dvec: Vector feature update [N, 3, hidden_channels]
        """
        # Compute cutoff
        cutoff = self.cutoff_fn(r_ij).unsqueeze(1)  # [E, 1]

        return equivariant_multi_head_attention_forward(
            x, vec, edge_index, r_ij, f_ij, d_ij,
            self.q_proj.weight, self.q_proj.bias,
            self.k_proj.weight, self.k_proj.bias,
            self.v_proj.weight, self.v_proj.bias,
            self.o_proj.weight, self.o_proj.bias,
            self.vec_proj.weight,
            self.dk_proj.weight if self.dk_proj is not None else None,
            self.dk_proj.bias if self.dk_proj is not None else None,
            self.dv_proj.weight if self.dv_proj is not None else None,
            self.dv_proj.bias if self.dv_proj is not None else None,
            self.layernorm.weight, self.layernorm.bias,
            self.layernorm.eps,
            self.num_heads,
            self.hidden_channels,
            self.head_dim,
            cutoff,
            self.act,
            self.attn_activation,
            self.vector_cutoff,
        )

    def __repr__(self):
        return (
            f"Model("
            f"hidden_channels={self.hidden_channels}, "
            f"num_heads={self.num_heads}, "
            f"vector_cutoff={self.vector_cutoff})"
        )


# Hyperparameters & Data Generation
B = 64
H = 128
num_heads = 8
num_rbf = 50

def get_inputs():
    torch.manual_seed(42)
    N = B
    E = N * 32  # ~32 neighbors per atom
    edge_index = torch.randint(0, N, (2, E), dtype=torch.long)
    r_ij = torch.rand(E) * 4.0 + 0.5  # distances in [0.5, 4.5]
    f_ij = torch.rand(E, num_rbf)
    d_ij = torch.randn(E, 3)
    x = torch.randn(N, H)
    vec = torch.randn(N, 3, H)
    return [x, vec, edge_index, r_ij, f_ij, d_ij]

def get_init_inputs():
    return [H, num_rbf, "both", num_heads, nn.SiLU(), nn.SiLU(), 0.0, 5.0, False]