"""
EvolutionOperator - Semi-Lagrangian motion-field advection: warp a radar frame
backward along a predicted motion field via grid_sample, then add an intensity
residual. The repeated per-timestep kernel of NowcastNet's evolution stage
(called 20x in forward to roll out 20 future frames).

From: nowcastnet/model/modules/evolution/evolution_operator.py:EvolutionOperator

Core operation (the AI4S fusion fragment):
  1. Reverse-flow / backtrace: coordinate_grid + motion_field  -> source coords
     (semi-Lagrangian: the pixel at (h,w) next frame comes from (y,x) this frame).
  2. Normalize horizontal coords [0,W-1]->[-1,1] and vertical [0,H-1]->[-1,1]
     (grid_sample's normalized coordinate convention, align_corners=True).
  3. stack -> permute [B,2,H,W] -> [B,H,W,2] (layout change for grid_sample).
  4. F.grid_sample(x, grid, mode, padding_mode, align_corners=True)  -> warped frame.
  5. x + intensity_field  (add the predicted intensity residual).

Why this is an AI4S domain operator:
  - Compute semantics = motion-field advection / backward warp (a physical
    transport operator on a spatial grid); squarely in the skill's priority
    "physics grid: grid remap / interpolation / coordinate transform" bucket.
  - Shape = 2D spatial grid (radar precipitation field), motion_field is a
    2-channel (dx,dy) flow. Both semantics and shape are AI4S.
  - High-frequency: called 20x per forward (one per predicted frame).

Runtime evidence (model_2... / nowcastnet-rewritten, 512x512, H200, real weights):
  - module::model.evo_operator [EvolutionOperator]: 9.57 ms / 200 calls over 10
    steps (3.6% of forward). Not the dominant cost (the GAN decoder is), but
    high-frequency and the only clearly-AI4S advection kernel. The coordinate
    arithmetic (add + normalize + stack + permute) around grid_sample is the
    fusion/launch-reduction target.

Notes (vs. source):
  - coordinate_grid is a DETERMINISTIC identity grid built from torch.arange
    (not a learned param); kept as a registered buffer recreated identically
    in _create_coordinate_grid (faithful, not a randn stand-in).
  - The source EvolutionNetwork/GenerativeDecoder/NoiseProjector are NOT
    included (generic UNet/CNN/GAN conv stacks, AI4S=0, out of scope). This
    operator is the per-timestep advection unit; the 20-call rollout loop lives
    in NowcastNet.forward and is represented here by a single call.
  - interpolation_mode/padding_mode defaults set to the real forward's values
    ('nearest', 'border') — overridable.
  - Only torch used.
  - Real production shape (B=1, H=W=512) used, not shrunk.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# Helper: identity coordinate grid (deterministic, from source _create_coordinate_grid)
# ==========================================
def _create_coordinate_grid(batch_size, height, width, device):
    """[B, 2, H, W] grid of (horizontal, vertical) pixel coordinates."""
    horizontal = torch.arange(0, width, device=device).view(1, -1).repeat(height, 1)
    vertical = torch.arange(0, height, device=device).view(-1, 1).repeat(1, width)
    horizontal = horizontal.view(1, 1, height, width).repeat(batch_size, 1, 1, 1)
    vertical = vertical.view(1, 1, height, width).repeat(batch_size, 1, 1, 1)
    return torch.cat((horizontal, vertical), dim=1)  # [B, 2, H, W]


def _normalize_coordinates(coordinates, size):
    return 2 * coordinates / max(size - 1, 1) - 1


# ==========================================
# Core EvolutionOperator (explicit tensors, no self)
# ==========================================
def evolution_operator(x, motion_field, intensity_field, coordinate_grid,
                       interpolation_mode="nearest", padding_mode="border"):
    """Semi-Lagrangian motion-field advection + intensity residual.

    Args:
      x              : [B, 1, H, W] current radar frame.
      motion_field   : [B, 2, H, W] predicted (horizontal, vertical) flow.
      intensity_field: [B, 1, H, W] predicted intensity residual.
      coordinate_grid: [B, 2, H, W] precomputed identity pixel grid (h, v coords).
    Returns:
      [B, 1, H, W] advected frame.
    """
    _, _, height, width = x.shape

    # 1. reverse flow: source coordinate = identity grid + motion
    coordinate_grid = coordinate_grid + motion_field

    # 2. normalize to [-1, 1] per grid_sample convention (align_corners=True)
    normalized_width = _normalize_coordinates(coordinate_grid[:, 0, :, :], width)
    normalized_height = _normalize_coordinates(coordinate_grid[:, 1, :, :], height)

    # 3. stack + permute [B,2,H,W] -> [B,H,W,2]
    normalized_coordinate_grid = torch.stack(
        (normalized_width, normalized_height), dim=1
    ).permute(0, 2, 3, 1)

    # 4. backward warp
    x = F.grid_sample(
        input=x,
        grid=normalized_coordinate_grid,
        mode=interpolation_mode,
        padding_mode=padding_mode,
        align_corners=True,
    )

    # 5. intensity residual
    return x + intensity_field


# ==========================================
# Model wrapper
# ==========================================
class Model(nn.Module):
    def __init__(self, batch_size=1, height=512, width=512):
        super().__init__()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.register_buffer(
            "coordinate_grid",
            _create_coordinate_grid(batch_size, height, width, device),
        )

    def forward(self, x, motion_field, intensity_field):
        return evolution_operator(
            x, motion_field, intensity_field, self.coordinate_grid
        )


# ==========================================
# Hyperparameters & data generation (real production shape)
# ==========================================
B = 1            # config.batch_size default 1 (baked into EvolutionOperator grid)
H = 512          # config.image_height default 512
W = 512          # config.image_width default 512



PROFILES = {
    "default-small": {'H': 128, 'W': 128},
    "source-shape": {'H': H, 'W': W},
}
DEFAULT_PROFILE = "default-small"


def get_profile(profile_name=None):
    profile_name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[profile_name])
    except KeyError as exc:
        raise ValueError(f"unknown profile {profile_name!r}; choose from {tuple(PROFILES)}") from exc


def get_inputs(profile_name=None):
    """Tensors passed to Model.forward(...). Returns a list.
    x: a radar frame [B,1,H,W] float32 (~[0,128] dBZ-like; values irrelevant to
       the op, use randn). motion_field: [B,2,H,W] small-magnitude flow.
    intensity_field: [B,1,H,W] residual.
    """
    profile = get_profile(profile_name)
    H = profile['H']
    W = profile['W']
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.rand(B, 1, H, W, device=device, dtype=torch.float32) * 128.0
    # motion vectors are small (sub-pixel-ish displacements)
    motion_field = torch.randn(B, 2, H, W, device=device, dtype=torch.float32) * 2.0
    intensity_field = torch.randn(B, 1, H, W, device=device, dtype=torch.float32) * 5.0
    return [x, motion_field, intensity_field]


def get_init_inputs(profile_name=None):
    """Positional args for Model.__init__ (order matches signature)."""
    profile = get_profile(profile_name)
    H = profile['H']
    W = profile['W']
    return [B, H, W]


if __name__ == "__main__":
    m = Model(*get_init_inputs()).eval()
    inputs = get_inputs()
    m = m.to(inputs[0].device)
    with torch.inference_mode():
        out = m(*inputs)
    print("output:", type(out).__name__, tuple(out.shape), out.dtype,
          "finite:", bool(torch.isfinite(out).all()))
    assert out.shape == (B, 1, H, W)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    print("SELF-VERIFY PASSED")
