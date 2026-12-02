"""
FractionBounding - clamp a slice of channels then scale by a "total" channel.

From: /home/ailab/anaconda3/envs/AIFS_SINGLE_1/lib/python3.11/site-packages/anemoi/models/layers/bounding.py:FractionBounding

Core operation:
  1. gather  -> x[..., data_index]               (advanced indexing)
  2. hardtanh(min_val, max_val) on that slice    (inlined from the
     HardtanhBounding super().forward call)
  3. scatter -> x[..., data_index] = clamped     (index_put_)
  4. gather  -> x[..., total_variable]
  5. in-place multiply: x[..., data_index] *= x[..., total_variable]
     (broadcast over the last dim; total_variable has length 1)

Physical motivation: in AIFS, FractionBounding enforces e.g.
Cp = clamp(Cp_raw, 0, 1) * Tp, i.e. convective precipitation is a
fraction of total precipitation. The hardtanh keeps the fraction in
[0, 1] and the multiply re-scales to mass-conserving units.

Notes:
  - Subclass of HardtanhBounding in the source; super().forward() is inlined
    here so the file is self-contained.
  - data_index / total_variable are plain int32 CPU tensors in the source
    (anemoi.models.data_indices.tensor.InputTensorIndex stores them as
    `torch.Tensor(...).to(torch.int)` without registering them as buffers).
    Each forward therefore pays a host->device copy before the gather;
    constructed inside __init__ as plain attributes (NOT buffers) so
    .to(device) does not move them, faithfully reproducing the pattern.
  - min_val / max_val do not affect kernel selection (only shape/dtype do),
    so the canonical fraction range [0.0, 1.0] is used.
  - Drops the BaseBounding._create_index() machinery (InputTensorIndex,
    name_to_index dict, variable-name lookups) - only the resolved int32
    index tensors matter for the kernel pattern.
  - get_init_inputs() returns scalars only (KernelBench convention); the
    index tensors are constructed inside Model.__init__ from those scalars.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ==========================================
# Core fraction_bounding operator (explicit tensors)
# ==========================================
def fraction_bounding(
    x: Tensor,
    data_index: Tensor,
    total_variable: Tensor,
    min_val: float,
    max_val: float,
) -> Tensor:
    """Functional core. Mirrors FractionBounding.forward exactly.

    x: (..., V) input. data_index: int tensor selecting which of V channels
    to bound. total_variable: int tensor of length 1 selecting the "total"
    channel that the bounded slice is scaled by.
    """
    # HardtanhBounding.forward (inlined super() call)
    x[..., data_index] = F.hardtanh(x[..., data_index], min_val=min_val, max_val=max_val)
    # Fraction-of-total step
    x[..., data_index] *= x[..., total_variable]
    return x


# ==========================================
# Model wrapper for end-to-end testing
# ==========================================
class Model(nn.Module):
    def __init__(
        self,
        var_dim: int,
        data_index_len: int,
        min_val: float,
        max_val: float,
    ):
        super().__init__()
        # Plain attributes (NOT buffers) to mirror the source's
        # InputTensorIndex._only behaviour - see file docstring.
        torch.manual_seed(42)
        perm = torch.randperm(var_dim)
        self.data_index = perm[:data_index_len].clone().to(torch.int)
        self.total_variable = perm[data_index_len:data_index_len + 1].clone().to(torch.int)
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: Tensor) -> Tensor:
        return fraction_bounding(
            x,
            self.data_index,
            self.total_variable,
            self.min_val,
            self.max_val,
        )


# ==========================================
# Hyperparameters & Data Generation
# ==========================================
# AIFS-Single-1.0 inference, single GPU, batch=1.
# Resolved from trace 20260618_164914 inside
#   module::model.model.boundings.2 [FractionBounding]:
#     aten::index           input dims = [[1, 1, 542080, 102], []]
#     aten::hardtanh        input dims = [[1, 1, 542080, 2], [], []]
#     aten::index_put_      input dims = [[1, 1, 542080, 102], [], [542080, 2], []]
#     aten::mul_            input dims = [[1, 1, 542080, 2], [1, 1, 542080, 1]]
#
# boundings.3 is the same op chain with DATA_INDEX_LEN=3 (mul_ broadcasts
# [1,1,542080,3] *= [1,1,542080,1]).
B = 1
ENSEMBLE = 1
GRID = 542080           # N320 octahedral grid node count (output grid)
VARS = 102              # internal_model.output channel count
DATA_INDEX_LEN = 2      # boundings.2; use 3 to mirror boundings.3
MIN_VAL = 0.0           # canonical fraction lower bound
MAX_VAL = 1.0           # canonical fraction upper bound



PROFILES = {
    "default-small": {'GRID': 2048},
    "source-shape": {'GRID': GRID},
}
DEFAULT_PROFILE = "default-small"


def get_profile(profile_name=None):
    profile_name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[profile_name])
    except KeyError as exc:
        raise ValueError(f"unknown profile {profile_name!r}; choose from {tuple(PROFILES)}") from exc


def get_inputs(profile_name=None):
    """Tensors fed into Model.forward(...). Returns a list."""
    profile = get_profile(profile_name)
    GRID = profile['GRID']
    torch.manual_seed(42)
    x = torch.randn(B, ENSEMBLE, GRID, VARS, dtype=torch.float32)
    return [x]


def get_init_inputs(profile_name=None):
    """Args for Model(...). Returns a list in positional order.

    Scalars only (KernelBench convention); Model.__init__ constructs the
    index tensors from these.
    """
    get_profile(profile_name)
    return [VARS, DATA_INDEX_LEN, MIN_VAL, MAX_VAL]