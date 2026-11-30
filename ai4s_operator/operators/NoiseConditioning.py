"""
NoiseConditioning - generate per-node latent noise and run an MLP encoder.

From: /home/ailab/anaconda3/envs/AIFS_ENS_1/lib/python3.11/site-packages/anemoi/models/layers/ensemble.py:NoiseConditioning
      (class does not exist in AIFS_SINGLE_1's anemoi-models 0.3.1; ENS-only addition)

Core operation (the AIFS-ENS-1.0 runtime path; NoiseConditioning subclass
of NoiseInjector with `self.projection = None`):
  1. noise = randn(*noise_ref.shape[:-1], noise_channels) * noise_std
  2. noise = noise_mlp(noise)       # LayerNorm -> Linear -> GELU -> Linear
  3. return (x, noise)               # x is passed through untouched

`noise` is what later goes into [[ConditionalLayerNorm]] as the `cond` arg.

Notes:
  - NoiseInjector (parent class) keeps a final Linear projection that folds
    noise into the channel dim of x: `Linear(num_channels + noise_channels,
    num_channels)`. NoiseConditioning sets that projection to None and
    instead returns the noise tensor separately. The ENS runtime uses the
    NoiseConditioning path (verified at runtime: `nc.projection is None`).
  - The MLP source class lives at anemoi.models.layers.mlp.MLP with
    `n_extra_layers=-1, activation="GELU", final_activation=False,
    layer_norm=True`. For n_extra_layers=-1 the body collapses to:
        Sequential(Linear(in, hidden), GELU, Linear(hidden, out))
    preceded by an outer LayerNorm. We inline that exact pattern here.
  - Distributed paths (shard_tensor, checkpoint(... use_reentrant=False))
    are dropped; on a single GPU they collapse to identity passes.
  - Production sizes from trace 20260623_201742 inside
    module::model.model.noise_injector [NoiseConditioning]:
      noise_ref     : (bse=1 * hidden_grid=40320, 1024)
      noise_channels: 4   (noise_channels_dim)
      mlp hidden    : 32  (noise_mlp_hidden_dim)
      noise_std     : 1
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# ==========================================
# Core noise_conditioning (explicit tensors)
# ==========================================
def noise_conditioning(
    x: Tensor,
    noise_ref: Tensor,
    ln_weight: Tensor, ln_bias: Tensor,
    fc1_weight: Tensor, fc1_bias: Tensor,
    fc2_weight: Tensor, fc2_bias: Tensor,
    noise_channels: int,
    noise_std: float,
) -> tuple[Tensor, Tensor]:
    """Functional core.

    Returns (x, noise) where noise has shape `(*noise_ref.shape[:-1], noise_channels)`
    and is the result of feeding randn through the (LN, Linear, GELU, Linear) MLP.
    """
    tensor_shape = (*noise_ref.shape[:-1], noise_channels)
    noise = torch.randn(
        tensor_shape, dtype=noise_ref.dtype, device=noise_ref.device
    ) * noise_std

    # MLP(noise) with layer_norm=True, n_extra_layers=-1, activation="GELU":
    #   LayerNorm -> Linear -> GELU -> Linear   (no final activation)
    y = F.layer_norm(noise, (noise_channels,), ln_weight, ln_bias)
    y = F.linear(y, fc1_weight, fc1_bias)
    y = F.gelu(y)
    y = F.linear(y, fc2_weight, fc2_bias)
    return x, y

# ==========================================
# Model wrapper for end-to-end testing
# ==========================================
class Model(nn.Module):
    """NoiseConditioning runtime path: produces noise from a noise_ref tensor
    and runs the noise_mlp encoder. `x` is passed through untouched."""

    def __init__(
        self,
        noise_std: float,
        noise_channels_dim: int,
        noise_mlp_hidden_dim: int,
        num_channels: int,
    ):
        super().__init__()
        assert noise_channels_dim > 0
        assert noise_mlp_hidden_dim > 0

        self.noise_std = noise_std
        self.noise_channels = noise_channels_dim
        self.num_channels = num_channels  # unused in NoiseConditioning forward; kept for parity

        # MLP body matches anemoi.models.layers.mlp.MLP(... n_extra_layers=-1,
        # activation="GELU", final_activation=False, layer_norm=True ).
        self.noise_mlp_layer_norm = nn.LayerNorm(noise_channels_dim)
        self.noise_mlp_fc1 = nn.Linear(noise_channels_dim, noise_mlp_hidden_dim)
        self.noise_mlp_fc2 = nn.Linear(noise_mlp_hidden_dim, noise_channels_dim)

        # NoiseConditioning sets projection to None; preserved for symmetry.
        self.projection = None

    def forward(self, x: Tensor, noise_ref: Tensor) -> tuple[Tensor, Tensor]:
        return noise_conditioning(
            x, noise_ref,
            self.noise_mlp_layer_norm.weight, self.noise_mlp_layer_norm.bias,
            self.noise_mlp_fc1.weight, self.noise_mlp_fc1.bias,
            self.noise_mlp_fc2.weight, self.noise_mlp_fc2.bias,
            noise_channels=self.noise_channels,
            noise_std=self.noise_std,
        )

# ==========================================
# Hyperparameters & Data Generation
# ==========================================
# AIFS-ENS-1.0 inference, bse=1.
# Resolved from the loaded checkpoint:
#   nc.noise_std=1, nc.noise_channels=4,
#   nc.noise_mlp: Sequential(Linear(4->32), GELU, Linear(32->4)) + LayerNorm(4)
#   nc.projection is None
# and from trace 20260623_201742:
#   module::model.model.noise_injector.noise_mlp.layer_norm  LN over last dim = 4
#   module::model.model.noise_injector.noise_mlp.mlp.0       Linear 4 -> 32
#   module::model.model.noise_injector.noise_mlp.mlp.2       Linear 32 -> 4
#   noise_ref shape inferred from x_hidden_latent dim 0: bse*40320 = 40320.
GRID = 40320           # hidden mesh node count
NUM_CHANNELS = 1024    # checkpoint embed_dim
NOISE_STD = 1.0
NOISE_CHANNELS_DIM = 4
NOISE_MLP_HIDDEN_DIM = 32

def get_inputs():
    """Tensors fed into Model.forward(...). Returns a list.

    Order: (x, noise_ref). NoiseConditioning ignores x.shape beyond passing it
    through, but the source signature places it first.
    """
    torch.manual_seed(42)
    # x is x_latent (hidden grid encoded by the encoder); shape (bse*hidden, num_channels)
    x = torch.randn(GRID, NUM_CHANNELS, dtype=torch.float32)
    # noise_ref is x_hidden_latent (raw hidden grid node embedding)
    noise_ref = torch.randn(GRID, NUM_CHANNELS, dtype=torch.float32)
    return [x, noise_ref]

def get_init_inputs():
    """Args for Model(...). Returns a list in positional order."""
    return [NOISE_STD, NOISE_CHANNELS_DIM, NOISE_MLP_HIDDEN_DIM, NUM_CHANNELS]
