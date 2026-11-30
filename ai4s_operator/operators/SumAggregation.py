"""
SumAggregation - Sum-reduce per destination-node messages (scatter_add kernel).

From: /home/ailab/anaconda3/envs/AIFS_SINGLE_1/lib/python3.11/site-packages/torch_geometric/nn/aggr/basic.py:SumAggregation
      (delegates to torch_geometric.nn.aggr.Aggregation.reduce -> torch_geometric.utils.scatter)

Core operation:
  Given per-edge messages x of shape (E, ..., F) and a per-edge dst index
  of shape (E,), produce out of shape (N_dst, ..., F) where:
      out[i] = sum over edges e with index[e] == i of x[e]

  Lowered op chain (from the AIFS-Single-1.0 trace, decoder conv aggr_module):
      aten::view          [E]                       # flatten index
      aten::expand_as     [E, 1, 1] -> [E, H, D]    # broadcast index across feature dims
      aten::new_zeros     out buffer (N_dst, H, D)  # allocate
      aten::scatter_add_  out <- src                # the actual GPU kernel

Notes:
  - This is the `aggr_module` slot of GraphTransformerConv.MessagePassing.
    It is the FINAL aggregation step (msg per edge -> per dst node sum),
    independent of the scatter-softmax that precedes it inside
    [[GraphTransformerConv]].
  - torch_geometric -> torch only: rewritten as `torch.zeros + scatter_add_`,
    which is what `torch_geometric.utils.scatter(reduce="sum")` lowers to on
    CUDA when `torch_scatter` is not installed.
  - The CSR / ptr branch of Aggregation.reduce is dropped (the MessagePassing
    aggregate path passes `index`, never `ptr`, in this model).
  - `dim` is hard-coded to 0 here: torch_geometric uses dim=-2 with a 3D
    (E, H, D) tensor, which is equivalent to dim=0 on a (E, ...) layout.
  - Production shapes from the AIFS-Single-1.0 trace
    (module::model.model.decoder.proc.conv.aggr_module, the heaviest call):
      scatter_add_(out[542080, 16, 64], index[1626240], src[1626240, 16, 64])
    Encoder side: out[40320, 16, 64] <- src[748388, 16, 64].
"""

import torch
import torch.nn as nn
from torch import Tensor

# ==========================================
# Core sum_aggregation (explicit tensors)
# ==========================================
def sum_aggregation(
    x: Tensor,
    index: Tensor,
    dim_size: int,
) -> Tensor:
    """Functional core.

    x        : (E, *feature_shape)
    index    : (E,) int64, values in [0, dim_size)
    dim_size : N_dst, the size of output along dim 0
    returns  : (dim_size, *feature_shape) with sum-reduce along dim 0.
    """
    out_shape = (dim_size,) + x.shape[1:]
    out = torch.zeros(out_shape, dtype=x.dtype, device=x.device)

    # Broadcast index across feature dims to match x's shape, as torch_geometric does.
    view_shape = (index.shape[0],) + (1,) * (x.dim() - 1)
    idx = index.view(view_shape).expand_as(x)

    out.scatter_add_(0, idx, x)
    return out

# ==========================================
# Model wrapper for end-to-end testing
# ==========================================
class Model(nn.Module):
    """Stateless wrapper. SumAggregation has no parameters."""

    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor, index: Tensor, dim_size: int) -> Tensor:
        return sum_aggregation(x, index, dim_size)

# ==========================================
# Hyperparameters & Data Generation
# ==========================================
# Production sizes from trace 20260618_164914, decoder mapper aggr_module
# (the heavier of the two calls; encoder side is ~46% of these counts):
#   scatter_add_(out[542080, 16, 64], index_broadcast[1626240, 16, 64], src[1626240, 16, 64])
NUM_EDGES = 1626240
NUM_DST = 542080
NUM_HEADS = 16
HEAD_DIM = 64

def get_inputs():
    """Tensors fed into Model.forward(...). Returns a list.

    Order matches forward(x, index, dim_size).
    """
    torch.manual_seed(42)
    x = torch.randn(NUM_EDGES, NUM_HEADS, HEAD_DIM, dtype=torch.float32)
    index = torch.randint(0, NUM_DST, (NUM_EDGES,), dtype=torch.long)
    return [x, index, NUM_DST]

def get_init_inputs():
    """Args for Model(...). Returns a list in positional order."""
    return []
