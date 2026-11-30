"""
SPADE - Spatially-Adaptive (DE) normalization conditioned on a physical field:
instance-normalize features, then modulate them with spatially-varying
gamma/beta affine parameters predicted (via conv) from a conditioning field
(here, the evolved precipitation field). The conditioning block of NowcastNet's
generative decoder, applied at every decoder resolution.

From: nowcastnet/model/modules/generation/generative_decoder.py:SPADE

Core operation (the fusion fragment):
  1. InstanceNorm2d(x, affine=False)  -> normalized features (param-free).
  2. F.adaptive_avg_pool2d(condition, x.shape[2:])  -> downsample the condition
     field to the feature spatial size (THIS IS THE RUNTIME HOTSPOT: 22.5% of
     the whole NowcastNet forward on 512x512, called 130x across the decoder).
  3. mlp_shared(condition): ReflectionPad -> Conv(label->64) -> ReLU  -> shared hidden.
  4. gamma = mlp_gamma(pad(condition_hidden))  (Conv 64->feat)  [B, C, H, W]
     beta  = mlp_beta(pad(condition_hidden))   (Conv 64->feat)  [B, C, H, W]
  5. spatially-adaptive affine: x = x * (1 + gamma) + beta.

Why included:
  - Runtime hotspot: adaptive_avg_pool2d alone = 59.5 ms / 130 calls over 10
    steps (22.5% of forward); SPADE modules are a large fraction of the 166 ms
    GenerativeDecoder. Repeated 8+ times per forward.
  - AI4S character (mild): a spatially-adaptive normalization whose affine
    parameters are predicted per-pixel from a *physical* conditioning field
    (the evolved radar/precip field). Spatial-grid shape + physically-conditioned
    semantics. Not a plain Conv+BN+ReLU; it is a spatially-varying affine driven
    by a label/field map (distinct, non-generic pattern).
  - Fusion space: adaptive_avg_pool + 3 convs + elementwise mul/add can reduce
    intermediate tensors and kernel launches; the gamma/beta pair shares the
    padded hidden activation.

Notes (vs. source):
  - Faithful to SPADE.__init__/forward (hidden_channels=64, kernel_size=3,
    ReflectionPad2d then Conv padding=0, InstanceNorm2d affine=False). The
    parametrized submodules (param_free_norm, mlp_shared, pad, mlp_gamma,
    mlp_beta) are passed to the functional core as explicit callable args
    (no self in the core); Model holds them. This mirrors the skill's
    functional-core + Model-wrapper pattern.
  - spectral_norm (used on GenBlock convs) is NOT applied inside SPADE's own
    convs in the source, so it is not present here either.
  - Only torch used.
  - Real production shape: feature map [1, 256, 64, 64] (head_0 norm at H/8 of
    512 input), condition [1, 20, 512, 512] (evo_channels=20 evolved field) —
    confirmed by the trace input shape [[1, 20, 512, 512], []] on
    adaptive_avg_pool2d. Not shrunk.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# Core SPADE operator (explicit args, no self)
# ==========================================
def spade(x, condition, param_free_norm, mlp_shared, pad, mlp_gamma, mlp_beta):
    """Spatially-adaptive normalization conditioned on a physical field.

    Args:
      x              : [B, C, Hf, Wf] feature map.
      condition      : [B, L, Hc, Wc] conditioning field (e.g. evolved precip),
                       adaptive-pooled to (Hf, Wf).
      param_free_norm: nn.InstanceNorm2d (affine=False).
      mlp_shared     : nn.Sequential (ReflectionPad -> Conv(L->64) -> ReLU).
      pad            : nn.ReflectionPad2d for the gamma/beta convs.
      mlp_gamma      : nn.Conv2d(64 -> C).
      mlp_beta       : nn.Conv2d(64 -> C).
    Returns:
      [B, C, Hf, Wf] spatially-modulated features.
    """
    # 1. param-free instance norm
    x = param_free_norm(x)

    # 2. downsample condition to feature spatial size
    condition = F.adaptive_avg_pool2d(condition, output_size=x.shape[2:])

    # 3. shared hidden branch
    condition = mlp_shared(condition)

    # 4. spatially-adaptive affine params
    gamma = mlp_gamma(pad(condition))
    beta = mlp_beta(pad(condition))

    # 5. spatially-adaptive affine (residual form: x*(1+gamma)+beta)
    return x * (1 + gamma) + beta


# ==========================================
# Model wrapper
# ==========================================
class Model(nn.Module):
    def __init__(self, feature_map_channels=256, label_map_channels=20):
        super().__init__()
        hidden_channels = 64
        kernel_size = 3
        padding_size = kernel_size // 2  # 1

        self.param_free_norm = nn.InstanceNorm2d(
            num_features=feature_map_channels, affine=False
        )
        self.mlp_shared = nn.Sequential(
            nn.ReflectionPad2d(padding=padding_size),
            nn.Conv2d(label_map_channels, hidden_channels, kernel_size, padding=0),
            nn.ReLU(),
        )
        self.pad = nn.ReflectionPad2d(padding=padding_size)
        self.mlp_gamma = nn.Conv2d(
            hidden_channels, feature_map_channels, kernel_size, padding=0
        )
        self.mlp_beta = nn.Conv2d(
            hidden_channels, feature_map_channels, kernel_size, padding=0
        )

    def forward(self, x, condition):
        return spade(
            x, condition, self.param_free_norm, self.mlp_shared,
            self.pad, self.mlp_gamma, self.mlp_beta,
        )


# ==========================================
# Hyperparameters & data generation (real production shape)
# ==========================================
FEATURE_MAP_CHANNELS = 256   # head_0 GenBlock feature channels at H/8 (base_channels*8)
LABEL_MAP_CHANNELS = 20      # evo_channels = pred_length = 20 (evolved precip field)
HF, WF = 64, 64             # H/8 of 512 input (head_0 SPADE resolution)
HC, WC = 512, 512           # full evolved-field resolution (pooled to 64x64)


def get_inputs():
    """Tensors passed to Model.forward(...). Returns a list.
    x: feature map [1, 256, 64, 64] float32. condition: evolved field [1, 20, 512, 512].
    """
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(1, FEATURE_MAP_CHANNELS, HF, WF, device=device, dtype=torch.float32)
    condition = torch.randn(1, LABEL_MAP_CHANNELS, HC, WC, device=device, dtype=torch.float32)
    return [x, condition]


def get_init_inputs():
    """Positional args for Model.__init__ (order matches signature)."""
    return [FEATURE_MAP_CHANNELS, LABEL_MAP_CHANNELS]


if __name__ == "__main__":
    m = Model(*get_init_inputs()).eval()
    inputs = get_inputs()
    m = m.to(inputs[0].device)
    with torch.inference_mode():
        out = m(*inputs)
    print("output:", type(out).__name__, tuple(out.shape), out.dtype,
          "finite:", bool(torch.isfinite(out).all()))
    assert out.shape == (1, FEATURE_MAP_CHANNELS, HF, WF)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    print("SELF-VERIFY PASSED")
