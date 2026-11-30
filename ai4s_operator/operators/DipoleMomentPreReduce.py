"""
DipoleMomentPreReduce - Dipole moment pre-reduction step.

From: [github](https://github.com/torchmd/torchmd-net) torchmdnet/models/output_modules.py:DipoleMoment.pre_reduce

Core operation:
  1. MLP projection of scalar features x
  2. Get atomic masses from atomic numbers z
  3. Compute center of mass: scatter(mass * pos, batch) / scatter(mass, batch)
  4. Displace positions from center of mass
  5. Multiply features by displacement: x * (pos - center_of_mass)

Notes:
  - Uses torch.scatter for center of mass computation
  - Atomic masses loaded from numpy array converted to torch tensor
  - All operations use torch builtins (no torch_geometric)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# Atomic masses from ASE (used in torchmdnet)
_atomic_masses = torch.tensor([
    1.007825,  # H
    4.002603,  # He
    6.015122,  # Li
    7.016004,  # Be
    12.000000, # C
    14.003074, # N
    15.994915, # O
    18.998403, # F
    20.994035, # Ne
    22.989770, # Na
    23.985042, # Mg
    26.981539, # Al
    27.981533, # Si
    28.976495, # P
    30.973762, # S
    31.972071, # Cl
    34.968853, # Ar
    38.963707, # K
    39.962594, # Ca
])
# Extend to cover common elements up to max_z=100
_atomic_masses = F.pad(_atomic_masses, (0, 100 - len(_atomic_masses)), mode='constant', value=1.0)
atomic_masses = _atomic_masses.clone()


def dipole_moment_pre_reduce(
    x: torch.Tensor,
    z: torch.Tensor,
    pos: torch.Tensor,
    batch: torch.Tensor,
    mlp_weight1: torch.Tensor,
    mlp_bias1: torch.Tensor,
    mlp_weight2: torch.Tensor,
    mlp_bias2: torch.Tensor,
    atomic_mass = None,
) :
    """
    Functional core of DipoleMoment pre-reduce.

    Args:
        x: Scalar features [N, hidden_channels]
        z: Atomic numbers [N]
        pos: Positions [N, 3]
        batch: Batch indices [N]
        mlp_weight1/bias1: First MLP layer [hidden, hidden]
        mlp_weight2/bias2: Second MLP layer [hidden, 1] (output)
        atomic_mass: Atomic masses tensor [max_z]

    Returns:
        x_processed: Dipole-preprocessed features [N, hidden_channels]
    """
    # MLP projection (matches source MLP with default activation "silu" and
    # num_hidden_layers=0: Linear(in, hidden) -> act -> Linear(hidden, out))
    x_mlp = F.linear(x, mlp_weight1, mlp_bias1)  # [N, hidden//2]
    x_mlp = F.silu(x_mlp)
    x_mlp = F.linear(x_mlp, mlp_weight2, mlp_bias2)  # [N, 1]

    # Get atomic masses
    if atomic_mass is None:
        atomic_mass = atomic_masses.to(x.dtype).to(x.device)
    mass = atomic_mass[z].view(-1, 1)  # [N, 1]

    # Compute center of mass: scatter(mass * pos, batch) / scatter(mass, batch)
    mass_pos = mass * pos  # [N, 1] * [N, 3] = [N, 3]
    cm_pos = scatter(mass_pos, batch, dim=0) / scatter(mass, batch, dim=0)  # [batch_size, 3]

    # Displace positions from center of mass
    pos_centered = pos - cm_pos[batch]  # [N, 3]

    # Multiply features by displacement
    x_processed = x_mlp * pos_centered  # [N, 1] * [N, 3] = [N, 3]

    return x_processed


def scatter(src: torch.Tensor, index: torch.Tensor, dim: int = 0, dim_size = None, reduce: str = "sum") :
    """Scatter helper using index_add.

    Only the ``sum`` reduce path is used by the dipole pre-reduce (matching the
    source ``scatter`` calls in ``DipoleMoment.pre_reduce``); the broken
    mean/max branches have been removed to keep the helper correct.
    """
    if dim_size is None:
        dim_size = int(index.max().item()) + 1 if index.numel() > 0 else 0
    if reduce != "sum":
        raise ValueError(f"Only reduce='sum' is supported, got {reduce!r}")
    if src.dim() > 1:
        out = torch.zeros(dim_size, src.size(1), dtype=src.dtype, device=src.device)
    else:
        out = torch.zeros(dim_size, dtype=src.dtype, device=src.device)
    out = out.index_add(dim, index, src)
    return out


class Model(nn.Module):
    r"""Dipole moment output module.

    From: torchmdnet output modules for molecular property prediction.
    """

    def __init__(
        self,
        hidden_channels: int,
        activation: str = "silu",
        reduce_op: str = "sum",
        dtype: torch.dtype = torch.float,
        static_shapes: bool = False,
        **kwargs,
    ):
        super(Model, self).__init__()
        # Simple MLP for projection
        self.output_network = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2, dtype=dtype),
            nn.SiLU() if activation == "silu" else (nn.Mish() if activation == "mish" else getattr(nn, activation.capitalize())()),
            nn.Linear(hidden_channels // 2, 1, dtype=dtype),
        )
        atomic_mass = _atomic_masses.to(dtype)
        self.register_buffer("atomic_mass", atomic_mass)

    def forward(
        self,
        x: torch.Tensor,
        v,
        z: torch.Tensor,
        pos: torch.Tensor,
        batch: torch.Tensor,
        box=None,
    ):
        return self.pre_reduce(x, v, z, pos, batch, box)

    def pre_reduce(
        self,
        x: torch.Tensor,
        v,
        z: torch.Tensor,
        pos: torch.Tensor,
        batch: torch.Tensor,
        box = None,
    ) :
        """
        Pre-reduce step for dipole moment calculation.

        Args:
            x: Scalar features [N, hidden_channels]
            v: Vector features (unused)
            z: Atomic numbers [N]
            pos: Positions [N, 3]
            batch: Batch indices [N]
            box: Box vectors (unused)

        Returns:
            x_processed: Dipole-preprocessed features [N, 3]
        """
        return dipole_moment_pre_reduce(
            x, z, pos, batch,
            self.output_network[0].weight, self.output_network[0].bias,
            self.output_network[2].weight, self.output_network[2].bias,
            self.atomic_mass,
        )

    def post_reduce(self, x: torch.Tensor) :
        """Post-reduce: compute norm of dipole moment."""
        return torch.norm(x, dim=-1, keepdim=True)


# Hyperparameters & Data Generation
B = 64
H = 128

def get_inputs():
    torch.manual_seed(42)
    N = B
    x = torch.randn(N, H)
    z = torch.randint(0, 10, (N,), dtype=torch.long)  # Light atoms for test
    pos = torch.randn(N, 3)
    batch = torch.randint(0, 4, (N,), dtype=torch.long)
    return [x, None, z, pos, batch, None]

def get_init_inputs():
    return [H, "silu", "sum", torch.float, False]