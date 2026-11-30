"""
HardtanhBounding - clamp a slice of channels to [min_val, max_val] in place.

From: /home/ailab/anaconda3/envs/AIFS_SINGLE_1/lib/python3.11/site-packages/anemoi/models/layers/bounding.py:HardtanhBounding

Core operation:
  1. gather  -> x[..., data_index]               (advanced indexing)
  2. hardtanh(min_val, max_val) on that slice
  3. scatter -> x[..., data_index] = clamped     (index_put_)

Notes:
  - data_index is a plain int32 CPU tensor in the source (see
    InputTensorIndex._only). It is NOT registered as a buffer, so
    model.to(device) does not move it and every forward pays a host->device
    copy before the gather. The extraction preserves that pattern.
  - min_val / max_val do not affect kernel selection (only shape/dtype do).
  - Drops the BaseBounding._create_index() machinery (InputTensorIndex,
    name_to_index dict, variable-name lookups).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# ==========================================
# Core hardtanh_bounding operator (explicit tensors)
# ==========================================
def hardtanh_bounding(
    x: Tensor,
    data_index: Tensor,
    min_val: float,
    max_val: float,
) -> Tensor:
    """Functional core. x: (..., V).  data_index selects which channels to clamp."""
    x[..., data_index] = F.hardtanh(x[..., data_index], min_val=min_val, max_val=max_val)
    return x

# ==========================================
# Model wrapper for end-to-end testing
# ==========================================
class Model(nn.Module):
    def __init__(
        self,
        data_index: Tensor,
        min_val: float,
        max_val: float,
    ):
        super().__init__()
        self.data_index = data_index   # plain attribute, see file docstring
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: Tensor) -> Tensor:
        return hardtanh_bounding(x, self.data_index, self.min_val, self.max_val)

# ==========================================
# Hyperparameters & Data Generation
# ==========================================
# AIFS-Single-1.0 inference, single GPU, batch=1.
# Resolved from trace 20260618_164914 inside
#   module::model.model.boundings.1 [HardtanhBounding]:
#     aten::index           input dims = [[1, 1, 542080, 102], []]
#     aten::hardtanh        input dims = [[1, 1, 542080, 3], [], []]
#     aten::index_put_      input dims = [[1, 1, 542080, 102], [], [542080, 3], []]
B = 1
ENSEMBLE = 1
GRID = 542080          # N320 octahedral grid node count
VARS = 102             # internal_model.output channel count
DATA_INDEX_LEN = 3     # boundings.1
MIN_VAL = 0.0          # numeric values do not affect the kernel
MAX_VAL = 1.0

def get_inputs():
    """Tensors fed into Model.forward(...). Returns a list."""
    torch.manual_seed(42)
    x = torch.randn(B, ENSEMBLE, GRID, VARS, dtype=torch.float32)
    return [x]

def get_init_inputs():
    """Args for Model(...). Returns a list in positional order."""
    torch.manual_seed(42)
    data_index = torch.randperm(VARS)[:DATA_INDEX_LEN].clone().to(torch.int)
    return [data_index, MIN_VAL, MAX_VAL]
