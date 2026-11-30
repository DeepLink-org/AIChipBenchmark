"""
NavierStokesPINNResidual - Physics-Informed Neural Network (PINN) Navier-Stokes
PDE residual: compute the continuity + x/y-momentum residuals of the 2D
incompressible Navier-Stokes equations via torch.autograd, by differentiating
the network's predicted wind field (u10, v10) w.r.t. the spatial/temporal
coordinate inputs.

From: models/model_2.py:ClimatePINN.forward (compute_physics=True branch)
      (the compute_physics block is byte-for-byte identical across all five
      variants model_0 / model_0_Re / model_1 / model_2 / model_3; only the
      Reynolds-number source differs. This sample mirrors model_2, the default
      run variant and the one profiled as the runtime hotspot.)

Core operation (the AI4S fusion fragment):
  1. Take the network output `outputs [B,3,H,W]` whose channels 1,2 are the
     predicted wind components u_pred, v_pred. `outputs` is a function of the
     coordinate inputs x, y, t_expanded (all requires_grad=True) through the
     CoordProcessor + feature_combiner conv stack.
  2. First derivatives by autograd: u_x, u_y, u_t, v_x, v_y, v_t
     (6 x torch.autograd.grad, create_graph=True so the graph stays
     differentiable for the second derivatives).
  3. Second derivatives by autograd: u_xx, u_yy, v_xx, v_yy
     (4 x torch.autograd.grad, create_graph=True -> these are the
     double-backward kernels that dominate runtime: _convolution_double_backward).
  4. Reynolds number Re from the learnable log_re parameter (clamp+exp, with
     EMA smoothing identical to model_2::get_reynolds_number).
  5. Assemble the three Navier-Stokes residuals:
       e1 = u_x + u_y                                 (continuity)
       e2 = u_t + (u u_x + v u_y) - (1/Re)(u_xx + u_yy)   (x-momentum)
       e3 = v_t + (u v_x + v v_y) - (1/Re)(v_xx + v_yy)   (y-momentum)

Why this is a fusion-relevant AI4S hotspot:
  - Runtime profile (model_2, batch=32, H200): the compute_physics block is
    96.3% of forward CUDA time (371 ms/step vs 14 ms for the conv-only forward).
    The dominant kernels are aten::_convolution_double_backward and
    ConvolutionBackwardBackward0 (second-order autograd through the conv stack),
    plus a long tail of small elementwise mul / add / threshold_backward /
    elementwise_kernel launches from the derivative + advection + diffusion
    assembly. These intermediate derivative tensors (u_x..v_yy) and the
    advection/diffusion products are natural fusion / launch-reduction targets.

Notes (what was changed vs. the source model_2.py):
  - The MeteoEncoder and MaskEncoder CNNs are REMOVED. They are not on the
    autograd-differentiated path for the PDE residual (meteo/mask inputs do not
    require grad), so their *outputs* are replaced by explicit constant feature
    tensors of the matching shape [B, hidden_dim, H, W] (here torch.randn),
    passed in via get_inputs(). This preserves the exact downstream graph the
    physics differentiates through (cat -> feature_combiner convs) while
    dropping ~generic CNN encoders that are not AI4S-characteristic and not the
    hotspot. (meteo_encoder/mask_encoder are Conv+BN+ReLU+ResBlock = generic
    CNN pattern, explicitly out of scope.)
  - Dropout layers removed: identity in eval mode, contribute nothing to the
    autograd graph.
  - Training-only state removed: nn.MSELoss aggregation of e1/e2/e3 into a
    scalar physics_loss is dropped (the operator returns the raw residual
    fields e1,e2,e3, which is the fusion-relevant output); the EMA
    `previous_re` mutable state is kept inside the core because it is part of
    the Re computation, but is reset per Model instance.
  - Only torch is used. No external dependencies.
  - Real production shape is used (batch=32, grid 32x64, hidden_dim=64) - NOT
    shrunk. From train.py defaults: --batch_size 32, --hidden_dim 64; dataset.py
    grid 32(lat) x 64(lon).
"""

import torch
import torch.nn as nn


# ==========================================
# Helper modules (coord -> wind field network)
# ==========================================

class ResBlock(nn.Module):
    """Residual conv block (model_2). Kept because it sits on the
    double-backward path of feature_combiner and shapes the hotspot graph."""

    def __init__(self, in_channel):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channel, in_channel, kernel_size=3, stride=1, padding='same'),
            nn.BatchNorm2d(in_channel),
            nn.ReLU(),
            nn.Conv2d(in_channel, in_channel, kernel_size=3, stride=1, padding='same'),
            nn.BatchNorm2d(in_channel),
        )
        self.act = nn.ReLU()

    def forward(self, inp):
        out = self.conv_block(inp)
        out = out + inp
        return self.act(out)


class CoordProcessor(nn.Module):
    """Map (x, y, t) coordinate fields -> [B, hidden_dim, H, W] feature map.
    This is the entry point of the autograd-differentiated path."""

    def __init__(self, hidden_dim=64):
        super().__init__()
        self.coord_net = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, x, y, t):
        coords = torch.stack([x, y, t], dim=-1)          # [B, H, W, 3]
        processed = self.coord_net(coords)               # [B, H, W, C]
        return processed.permute(0, 3, 1, 2)             # [B, C, H, W]


# ==========================================
# Core NavierStokesPINNResidual operator (explicit tensors, no self)
# ==========================================

def navier_stokes_pinn_residual(outputs, x, y, t_expanded, log_re,
                                re_momentum=0.7, previous_re=None):
    """Functional core: compute the 2D incompressible Navier-Stokes PDE
    residuals of the predicted wind field via torch.autograd.

    Args:
      outputs      : [B, 3, H, W] network output; channels (1,2) = (u10, v10).
                     Must be a differentiable function of x, y, t_expanded
                     (all requires_grad=True, create_graph-capable).
      x, y         : [B, H, W] spatial coordinate fields (requires_grad).
      t_expanded   : [B, H, W] temporal coordinate field (requires_grad).
      log_re       : scalar tensor, learnable log-Reynolds-number parameter.
      re_momentum  : EMA smoothing factor for Re (model_2 default 0.7).
      previous_re  : previous smoothed Re (None on first call).

    Returns:
      (e1, e2, e3, re) where e1/e2/e3 are [B, H, W] residual fields and re is
      the (smoothed, differentiable) Reynolds number scalar.
    """
    u_pred = outputs[:, 1]   # u10
    v_pred = outputs[:, 2]   # v10

    ones_u = torch.ones_like(u_pred)
    ones_v = torch.ones_like(v_pred)

    # --- First derivatives (create_graph=True keeps the graph for 2nd derivs) ---
    u_x = torch.autograd.grad(u_pred, x, grad_outputs=ones_u,
                              create_graph=True, retain_graph=True)[0]
    u_y = torch.autograd.grad(u_pred, y, grad_outputs=ones_u,
                              create_graph=True, retain_graph=True)[0]
    u_t = torch.autograd.grad(u_pred, t_expanded, grad_outputs=ones_u,
                              create_graph=True, retain_graph=True)[0]

    v_x = torch.autograd.grad(v_pred, x, grad_outputs=ones_v,
                              create_graph=True, retain_graph=True)[0]
    v_y = torch.autograd.grad(v_pred, y, grad_outputs=ones_v,
                              create_graph=True, retain_graph=True)[0]
    v_t = torch.autograd.grad(v_pred, t_expanded, grad_outputs=ones_v,
                              create_graph=True, retain_graph=True)[0]

    # --- Second derivatives (double-backward; the runtime-dominant kernels) ---
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=ones_u,
                               create_graph=True, retain_graph=True)[0]
    u_yy = torch.autograd.grad(u_y, y, grad_outputs=ones_u,
                               create_graph=True, retain_graph=True)[0]

    v_xx = torch.autograd.grad(v_x, x, grad_outputs=ones_v,
                               create_graph=True, retain_graph=True)[0]
    v_yy = torch.autograd.grad(v_y, y, grad_outputs=ones_v,
                               create_graph=True, retain_graph=True)[0]

    # --- Reynolds number (clamp -> exp -> EMA), identical to model_2 ---
    log_lo = torch.log(torch.tensor(50.0, device=log_re.device, dtype=log_re.dtype))
    log_hi = torch.log(torch.tensor(1e5,  device=log_re.device, dtype=log_re.dtype))
    clamped_log_re = torch.clamp(log_re, min=log_lo, max=log_hi)
    current_re = torch.exp(clamped_log_re)
    if previous_re is None:
        previous_re = current_re
    smoothed_re = re_momentum * previous_re + (1.0 - re_momentum) * current_re

    # --- Navier-Stokes residuals ---
    e1 = u_x + u_y                                                # continuity
    e2 = u_t + (u_pred * u_x + v_pred * u_y) - (1.0 / smoothed_re) * (u_xx + u_yy)  # x-momentum
    e3 = v_t + (u_pred * v_x + v_pred * v_y) - (1.0 / smoothed_re) * (v_xx + v_yy)  # y-momentum

    return e1, e2, e3, smoothed_re


# ==========================================
# Model wrapper (end-to-end: coords -> wind field -> PDE residuals)
# ==========================================

class Model(nn.Module):
    """Coord-conditioned wind-field decoder + PINN Navier-Stokes residual.

    The meteo/mask encoder CNNs of the original ClimatePINN are dropped (not on
    the differentiated path); their feature outputs are supplied as explicit
    constant tensors `meteo_feat`, `mask_feat` via get_inputs().
    """

    def __init__(self, hidden_dim=64, initial_re=100.0):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.coord_processor = CoordProcessor(hidden_dim=hidden_dim)

        self.feature_combiner = nn.Sequential(
            nn.Conv2d(hidden_dim * 3, hidden_dim * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim * 2),
            nn.ReLU(),
            ResBlock(hidden_dim * 2),
            nn.Conv2d(hidden_dim * 2, 3, kernel_size=3, padding=1),
        )

        # Learnable log-Reynolds-number parameter (model_2).
        self.log_re = nn.Parameter(torch.log(torch.tensor(initial_re)))

        self.re_momentum = 0.7
        self.previous_re = None

    def forward(self, meteo_feat, mask_feat, coords):
        """meteo_feat, mask_feat : [B, hidden_dim, H, W] constant feature maps
           (stand-ins for the dropped meteo/mask encoder outputs).
           coords : [lons [B,H,W], lats [B,H,W], time [B]] normalized [0,1]."""
        x = coords[0].requires_grad_(True)    # [B, H, W]
        y = coords[1].requires_grad_(True)    # [B, H, W]
        t = coords[2].requires_grad_(True)    # [B]

        # Expand time to spatial dims (matches model_2 forward). t_expanded is
        # a non-leaf view of t; torch.autograd.grad(u_pred, t_expanded) below
        # differentiates w.r.t. this intermediate, exactly as the source does.
        t_expanded = t.view(-1, 1, 1).expand(-1, x.shape[1], x.shape[2])  # [B,H,W]

        coord_features = self.coord_processor(x, y, t_expanded)
        combined = torch.cat([meteo_feat, mask_feat, coord_features], dim=1)
        outputs = self.feature_combiner(combined)   # [B, 3, H, W]

        e1, e2, e3, re = navier_stokes_pinn_residual(
            outputs, x, y, t_expanded, self.log_re,
            self.re_momentum, self.previous_re)
        # Cache smoothed Re for the next forward (EMA), mirroring model_2.
        self.previous_re = re.detach()

        return outputs, (e1, e2, e3), re


# ==========================================
# Hyperparameters & data generation (real production shape)
# ==========================================

B = 32         # train.py default --batch_size 32
LAT = 32       # dataset.py grid: 32 lat
LON = 64       # dataset.py grid: 64 lon
HIDDEN_DIM = 64   # confirmed by state_dict shapes (e.g. meteo_encoder.cnn.0.weight: (64,2,3,3))


def get_inputs():
    """Tensors passed to Model.forward(...). Returns a list.
    meteo_feat / mask_feat are torch.randn stand-ins for the dropped
    meteo/mask encoder outputs (matching shape [B, hidden_dim, H, W]); coords
    are the normalized [0,1] spatial/temporal coordinate fields the residual is
    differentiated against."""
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meteo_feat = torch.randn(B, HIDDEN_DIM, LAT, LON, device=device, dtype=torch.float32)
    mask_feat = torch.randn(B, HIDDEN_DIM, LAT, LON, device=device, dtype=torch.float32)

    lon = torch.linspace(0.0, 1.0, LON, device=device)
    lat = torch.linspace(0.0, 1.0, LAT, device=device)
    grid_lat, grid_lon = torch.meshgrid(lat, lon, indexing="ij")     # [LAT, LON]
    lons = grid_lon.unsqueeze(0).expand(B, -1, -1).contiguous()      # [B, LAT, LON]
    lats = grid_lat.unsqueeze(0).expand(B, -1, -1).contiguous()      # [B, LAT, LON]
    time = torch.linspace(0.0, 1.0, B, device=device, dtype=torch.float32)  # [B]

    coords = [lons, lats, time]
    return [meteo_feat, mask_feat, coords]


def get_init_inputs():
    """Positional args for Model.__init__. Order matches __init__."""
    return [HIDDEN_DIM, 100.0]


if __name__ == "__main__":
    # Self-verification on the target GPU (mirrors the skill's Step G snippet,
    # but with torch.enable_grad() because physics residuals need autograd
    # even in eval mode - exactly as train.py validation does).
    m = Model(*get_init_inputs()).eval()
    inputs = get_inputs()
    m = m.to(inputs[0].device)
    with torch.enable_grad():
        outputs, (e1, e2, e3), re = m(*inputs)

    print("outputs:", type(outputs).__name__, tuple(outputs.shape), outputs.dtype)
    print("e1:", tuple(e1.shape), "finite:", bool(torch.isfinite(e1).all()))
    print("e2:", tuple(e2.shape), "finite:", bool(torch.isfinite(e2).all()))
    print("e3:", tuple(e3.shape), "finite:", bool(torch.isfinite(e3).all()))
    print("Re:", re.item())
    assert outputs.shape == (B, 3, LAT, LON)
    assert outputs.dtype == torch.float32
    assert torch.isfinite(outputs).all()
    for r in (e1, e2, e3):
        assert torch.isfinite(r).all()
    print("SELF-VERIFY PASSED")
