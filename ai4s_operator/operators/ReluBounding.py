"""
ReluBounding - apply ReLU to a slice of channels in place.

From: /home/ailab/anaconda3/envs/AIFS_SINGLE_1/lib/python3.11/site-packages/anemoi/models/layers/bounding.py:ReluBounding

Core operation:
  1. gather  -> x[..., data_index]               (advanced indexing)
  2. F.relu  on that slice                       (lowers to aten::clamp_min)
  3. scatter -> x[..., data_index] = relu(...)   (index_put_)

Notes:
  - data_index is a plain int32 CPU tensor in the source (see
    InputTensorIndex._only). It is NOT registered as a buffer, so every
    forward pays a host->device copy before the gather. The extraction
    preserves that pattern.
  - Drops the BaseBounding._create_index() machinery (InputTensorIndex,
    name_to_index dict, variable-name lookups).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# ==========================================
# Core relu_bounding operator (explicit tensors)
# ==========================================
def relu_bounding(x: Tensor, data_index: Tensor) -> Tensor:
    """Functional core. x: (..., V).  data_index selects which channels to ReLU."""
    x[..., data_index] = F.relu(x[..., data_index])
    return x

# ==========================================
# Model wrapper for end-to-end testing
# ==========================================
class Model(nn.Module):
    def __init__(self, data_index: Tensor):
        super().__init__()
        self.data_index = data_index   # plain attribute, see file docstring

    def forward(self, x: Tensor) -> Tensor:
        return relu_bounding(x, self.data_index)

# ==========================================
# Hyperparameters & Data Generation
# ==========================================
# AIFS-Single-1.0 inference, single GPU, batch=1.
# Resolved from trace 20260618_164914 inside
#   module::model.model.boundings.0 [ReluBounding]:
#     aten::index           input dims = [[1, 1, 542080, 102], []]
#     aten::relu            input dims = [[1, 1, 542080, 17]]
#     aten::clamp_min       input dims = [[1, 1, 542080, 17], []]
#     aten::index_put_      input dims = [[1, 1, 542080, 102], [], [542080, 17], []]
B = 1
ENSEMBLE = 1
GRID = 542080           # N320 octahedral grid node count
VARS = 102              # internal_model.output channel count
DATA_INDEX_LEN = 17     # boundings.0

def get_inputs():
    """Tensors fed into Model.forward(...). Returns a list."""
    torch.manual_seed(42)
    x = torch.randn(B, ENSEMBLE, GRID, VARS, dtype=torch.float32)
    return [x]

def get_init_inputs():
    """Args for Model(...). Returns a list in positional order."""
    torch.manual_seed(42)
    data_index = torch.randperm(VARS)[:DATA_INDEX_LEN].clone().to(torch.int)
    return [data_index]
