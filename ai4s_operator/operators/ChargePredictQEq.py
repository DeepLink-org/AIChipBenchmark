"""
ChargePredictQEq - Charge prediction with charge equilibration (QEq).

From: [github](https://github.com/torchmd/torchmd-net) torchmdnet/models/tensornet2.py:ChargePredict

Core operation:
  1. Decompose tensor X into I, A, S components
  2. Concatenate I, norm(A), norm(S) for molecular features
  3. MLP to predict charges and f parameters
  4. Compute f^2 and molecule-wise sum (scatter)
  5. Compute dQ = Q - sum(old_charges) / sum(f^2) per molecule
  6. Update charges: new = old + (f^2 / F_u) * dQ

Notes:
  - Uses torch.index_add for molecule-wise sum
  - Implements charge equilibration (QEq) method
  - Handles static shapes (dummy atom) for CUDA graphs
  - All parameters are explicit in functional core
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _decompose_tensor(tensor: torch.Tensor):
    """Full tensor decomposition into irreducible components.
    Input shape: [N, 3, 3, F]
    Returns: (I, A, S) where I is scalar, A is skew-symmetric, S is symmetric traceless
    """
    A = 0.5 * (tensor - tensor.transpose(1, 2))
    S = tensor - A
    I = (tensor.diagonal(dim1=1, dim2=2)).mean(-1)
    S = S - I_to_tensor(I)
    return I, A, S


def I_to_tensor(I: torch.Tensor) -> torch.Tensor:
    """Converts scalar to 3x3 I tensor with shape [N, 3, 3, F]"""
    return (
        I[:, None, None, :]
        * torch.eye(3, 3, device=I.device, dtype=I.dtype)[None, ..., None]
    )


def tensor_norm(tensor: torch.Tensor) -> torch.Tensor:
    """Computes Frobenius norm squared of tensor."""
    return (tensor ** 2).sum((1, 2))


def mol_sum(x: torch.Tensor, batch: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Molecule-wise sum using index_add.

    Args:
        x: Features [N, ...]
        batch: Batch indices [N]
        dim_size: Number of molecules

    Returns:
        Summed features [dim_size, ...]
    """
    if dim_size == 1:
        return x.sum(dim=0).unsqueeze(0)
    out = torch.zeros(dim_size, x.size(-1), device=x.device, dtype=x.dtype)
    out = out.index_add(0, batch, x)
    return out


def charge_predict_qeq_forward(
    old_charges: torch.Tensor,
    f: torch.Tensor,
    batch: torch.Tensor,
    Q_per_atom: torch.Tensor,
    dim_size: int,
    q_dim: int,
    static_shapes: bool = False,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """
    Functional core: QEq charge equilibration update.

    Implements the neutral charge equilibration step from TensorNet2's
    ChargePredict. Q is the per-atom total molecule charge (already
    broadcast from per-molecule to per-atom upstream).

    Args:
        old_charges: Initial predicted charges [N, q_dim]
        f: f parameters [N, q_dim]
        batch: Batch/molecule indices [N]
        Q_per_atom: Total molecule charge broadcast to each atom [N]
        dim_size: Number of molecules
        q_dim: Charge dimension
        static_shapes: Whether static shapes (dummy atom) are used
        epsilon: Small value for numerical stability

    Returns:
        new_charges: Updated charges [N, q_dim]
    """
    # If we are using static shapes we can skip the last dummy atom
    # NOTE: source (tensornet2.py ChargePredict.qeq) slices ONLY f, old_charges
    # and Q -- batch is never extended with a dummy atom in TensorNet2.forward
    # (only z/Q are extended), so batch must NOT be sliced here.
    if static_shapes:
        f = f[:-1]
        old_charges = old_charges[:-1]
        Q_per_atom = Q_per_atom[:-1]

    f_u = f ** 2  # [N, q_dim]

    F_u = mol_sum(f_u, batch, dim_size)  # [dim_size, q_dim]
    F_u = F_u + epsilon

    Q_u = mol_sum(old_charges, batch, dim_size)  # [dim_size, q_dim]

    # Q is per atom; dQ is the per-atom correction needed to reach neutrality
    dQ = Q_per_atom.unsqueeze(-1) - Q_u[batch]  # [N, q_dim]

    F_u = F_u[batch]  # [N, q_dim]
    _f = f_u / F_u  # [N, q_dim]
    new_charges = old_charges + _f * dQ  # [N, q_dim]

    if static_shapes:
        # add back the dummy atom so shapes match
        new_charges = torch.cat(
            (
                new_charges,
                torch.zeros(
                    (1, new_charges.shape[1]),
                    device=new_charges.device,
                    dtype=new_charges.dtype,
                ),
            ),
        )

    return new_charges


class Model(nn.Module):
    r"""Charge prediction with charge equilibration (QEq).

    From: TensorNet2 with Neutral Charge Equilibration; Combines AIMNet2 style
    neutral charge equilibration with TensorNet.
    """

    def __init__(
        self,
        hidden_channels: int,
        activation: nn.Module,
        q_dim: int = 16,
        static_shapes: bool = False,
    ):
        super(Model, self).__init__()
        self.q_dim = q_dim
        self.q_norm = nn.LayerNorm(3 * hidden_channels)
        # Match source MLP(3*hidden_channels, 2*q_dim, hidden_channels, act, num_hidden_layers=1):
        # Linear(3H, H) -> act -> Linear(H, H) -> act -> Linear(H, 2*q_dim)
        self.q_mlp = nn.Sequential(
            nn.Linear(3 * hidden_channels, hidden_channels),
            activation(),
            nn.Linear(hidden_channels, hidden_channels),
            activation(),
            nn.Linear(hidden_channels, 2 * q_dim),
        )
        self.static_shapes = static_shapes
        self.dim_size = 0

        self.reset_parameters()

    def reset_parameters(self):
        self.q_norm.reset_parameters()
        for layer in self.q_mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                layer.bias.data.fill_(0)

    def forward(self, X: torch.Tensor, batch: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
        """
        Args:
            X: Tensor features [N, 3, 3, H]
            batch: Batch indices [N]
            Q: Total molecule charge per molecule (scalar or [num_molecules])

        Returns:
            charges: Predicted charges [N, q_dim]
        """
        # Decompose tensor X into I, A, S
        I, A, S = _decompose_tensor(X)  # I: [N, H], A/S: [N, 3, 3, H]

        # Concatenate features: I, norm(A), norm(S)
        _x = torch.cat([I, tensor_norm(A), tensor_norm(S)], dim=-1)  # [N, 3*H]

        # LayerNorm + MLP -> charges and f
        _charges_f = self.q_mlp(self.q_norm(_x))  # [N, 2*q_dim]
        charges, _f = _charges_f[:, : self.q_dim], _charges_f[:, self.q_dim :]

        # Number of molecules
        self.dim_size = int(batch.max().item()) + 1

        # Broadcast per-molecule total charge to per-atom (as in source Q = Q[batch])
        if Q.numel() == 1:
            Q_per_atom = Q.view(-1).expand(batch.size(0))
        else:
            Q_per_atom = Q[batch]
        Q_per_atom = Q_per_atom.to(dtype=charges.dtype)

        # QEq charge equilibration update
        charges = charge_predict_qeq_forward(
            charges,
            _f,
            batch,
            Q_per_atom,
            self.dim_size,
            self.q_dim,
            self.static_shapes,
        )

        return charges

    def __repr__(self):
        return f"Model(q_dim={self.q_dim})"


# Hyperparameters & Data Generation
B = 64
H = 128
q_dim = 16


def get_inputs():
    torch.manual_seed(42)
    N = B
    X = torch.randn(N, 3, 3, H)
    batch = torch.randint(0, 4, (N,), dtype=torch.long)  # 4 molecules
    Q = torch.tensor([0.0])  # total molecule charge (neutral)
    return [X, batch, Q]


def get_init_inputs():
    return [H, nn.SiLU, q_dim, False]
