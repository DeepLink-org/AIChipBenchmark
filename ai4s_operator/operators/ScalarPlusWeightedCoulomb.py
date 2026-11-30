"""
ScalarPlusWeightedCoulomb - Scalar output plus weighted Coulomb interaction.

From: [github](https://github.com/torchmd/torchmd-net) torchmdnet/models/output_modules.py:ScalarPlusWeightedCoulomb.pre_reduce

Core operation:
  1. Extract charges from input features (after hidden_channels)
  2. MLP projection of scalar features to get per-atom energy
  3. For all-to-all mode: compute pairwise distances and charges
  4. Apply exponential cutoff damping for close-range interactions
  5. Compute Coulomb: q_i * q_j / r_ij with physical constants
  6. Weighted mean over charge channels using learned weights
  7. Scatter pairwise energies back to atoms using index_add

Notes:
  - Uses torch.triu_indices for pairwise computation
  - Exponential cutoff damping function for close-range
  - Physical constants from ASE (Hartree, Bohr)
  - All operations use torch builtins (no torch_geometric)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _exp_cutoff(d: torch.Tensor, rc: float) :
    """Short-range cutoff to damp close-range coulomb interaction."""
    # Clamp to [0, 1-1e6] to avoid division by zero
    d_clamped = torch.clamp(d / rc, 0, 1 - 1e-6)
    fc = torch.exp(-1.0 / (1.0 - d_clamped.pow(2))) / 0.36787944117144233
    return fc


def _triu_indices(x: torch.Tensor, batch: torch.Tensor) :
    """Compute upper triangular indices for pairs within same molecule."""
    N = x.shape[0]
    i, j = torch.triu_indices(N, N, 1, device=x.device, dtype=torch.long).unbind(0)
    mask = batch[i] == batch[j]
    return torch.stack([i[mask], j[mask]], dim=0)


def scalar_plus_weighted_coulomb_pre_reduce(
    x: torch.Tensor,
    v,
    z: torch.Tensor,
    pos: torch.Tensor,
    batch: torch.Tensor,
    box,
    hidden_channels: int = 128,
    q_dim: int = 1,
    qweights: torch.Tensor = None,
    mlp_weight1: torch.Tensor = None,
    mlp_bias1: torch.Tensor = None,
    mlp_weight2: torch.Tensor = None,
    mlp_bias2: torch.Tensor = None,
    coulomb_cutoff=None,
    static_shapes: bool = False,
    mode: str = "all_to_all",
    epsilon_solvent: float = 78.3,
):
    """
    Functional core of ScalarPlusWeightedCoulomb pre-reduce.

    Args:
        x: Input features [N, hidden_channels + q_channels]
        v: Vector features (unused)
        z: Atomic numbers [N]
        pos: Positions [N, 3]
        batch: Batch indices [N]
        box: Box vectors (for PBC, not implemented in pure torch version)
        hidden_channels: Number of hidden channels
        q_dim: Number of charge channels
        qweights: Weight tensor for charge channels [(num_interaction_layers+1)*q_dim]
        mlp_weight1/bias1: Trained first MLP Linear layer [hidden//2, hidden]
        mlp_weight2/bias2: Trained output MLP Linear layer [1, hidden//2]
        coulomb_cutoff: Cutoff distance for Coulomb interaction (if None, use all-to-all)
        static_shapes: Whether static shapes are used (dummy atom)
        mode: "all_to_all" or "cutoff"
        epsilon_solvent: Reaction field dielectric (cutoff mode only)

    Returns:
        x_out: Updated features with Coulomb contribution [N, 1]
    """
    # Extract charges (assumed to be at the end of x)
    charges = x[:, hidden_channels:]  # [N, q_dim]
    x_scalar = x[:, :hidden_channels]  # [N, hidden_channels]

    # MLP projection of scalar features using the TRAINED weights.
    # Matches source MLP(in=hidden, out=1, hidden=hidden//2, activation="silu",
    # num_hidden_layers=0): Linear(in,hidden) -> act -> Linear(hidden,out)
    x_mlp = F.linear(x_scalar, mlp_weight1, mlp_bias1)  # [N, hidden//2]
    x_mlp = F.silu(x_mlp)
    x_mlp = F.linear(x_mlp, mlp_weight2, mlp_bias2)  # [N, 1]

    # Physical constants (Hartree to eV, Bohr) - from ase.units / aimnet2
    _Hartree = 27.211386024367243
    _half_Hartree = 0.5 * _Hartree
    _Bohr = 0.5291772105638411
    _factor = _half_Hartree * _Bohr

    # Default qweights (ones) if not provided
    if qweights is None:
        qweights = torch.ones(q_dim, device=x.device, dtype=x.dtype)
    qweights = qweights.to(device=x.device, dtype=x.dtype)

    if mode == "all_to_all":
        # N^2 all-to-all computation
        edge_index = _triu_indices(x_scalar, batch)  # [2, num_pairs]
        num_pairs = edge_index.size(1)

        if num_pairs == 0:
            # No pairs, return just the MLP output
            return x_mlp

        # Get charges for pair atoms
        q_i = charges[edge_index[0]]  # [num_pairs, q_dim]
        q_j = charges[edge_index[1]]  # [num_pairs, q_dim]

        # Compute distances
        d_ij = torch.linalg.norm(
            pos[edge_index[0]] - pos[edge_index[1]], dim=-1
        )  # [num_pairs]

        # Avoid division by zero
        d_ij = d_ij.clamp(min=1e-8)

        # Charge product
        q_ij = q_i * q_j  # [num_pairs, q_dim]

        # Short-range damping, hyperparameter is from aimnet2
        fc = 1.0 - _exp_cutoff(d_ij, 4.6)  # [num_pairs]

        # Per edge Coulomb energy with short range damping
        e_ij = fc.unsqueeze(-1) * q_ij / d_ij.unsqueeze(-1)  # [num_pairs, q_dim]

        # Scale with Coulomb constant in eV and Angstrom unit system!
        e_ij = _factor * e_ij  # [num_pairs, q_dim]

        # Weighted mean over charge channels
        e_ij_weighted = torch.sum(e_ij * qweights.unsqueeze(0), dim=-1) / torch.sum(
            qweights
        )  # [num_pairs]

        # Sum into nodes using index_add
        e_i = torch.zeros(x_mlp.size(0), device=x_mlp.device, dtype=x_mlp.dtype)
        e_i = e_i.index_add(0, edge_index[0], e_ij_weighted)
        e_i = e_i.index_add(0, edge_index[1], e_ij_weighted)

        # Add to per-atom energy
        x_out = x_mlp + e_i.unsqueeze(-1)  # [N, 1]

    elif mode == "cutoff":
        # Cutoff code path with Reaction Field correction (OpenMM version).
        # Since OptimizedDistance is not available, fall back to an all-pairs
        # distance computation filtered by the cutoff and same-molecule mask.
        N = pos.size(0)
        d_ij_all = torch.linalg.norm(
            pos.unsqueeze(0) - pos.unsqueeze(1), dim=-1
        )  # [N, N]

        # Mask for pairs within cutoff and same molecule
        cutoff_val = coulomb_cutoff if coulomb_cutoff is not None else float("inf")
        mask = (d_ij_all < cutoff_val) & (batch.unsqueeze(0) == batch.unsqueeze(1))
        # Remove self interactions
        mask = mask & (~torch.eye(N, dtype=torch.bool, device=mask.device))

        i_idx, j_idx = torch.where(mask)
        num_pairs = i_idx.size(0)

        if num_pairs == 0:
            return x_mlp

        q_i = charges[i_idx]  # [num_pairs, q_dim]
        q_j = charges[j_idx]  # [num_pairs, q_dim]
        d_ij = d_ij_all[i_idx, j_idx].clamp(min=1e-8)  # [num_pairs]

        # Charge product
        q_ij = q_i * q_j  # [num_pairs, q_dim]

        # Short-range damping, hyperparameter is from aimnet2
        fc = 1.0 - _exp_cutoff(d_ij, 4.6)  # [num_pairs]

        # Reaction field implementation (uses the OpenMM version)
        k_rf = (
            (1.0 / coulomb_cutoff**3)
            * (epsilon_solvent - 1.0)
            / (2.0 * epsilon_solvent + 1.0)
        )
        c_rf = (
            (1.0 / coulomb_cutoff)
            * (3.0 * epsilon_solvent)
            / (2.0 * epsilon_solvent + 1.0)
        )
        e_ij = (
            fc.unsqueeze(-1)
            * q_ij
            * (1.0 / d_ij + k_rf * d_ij**2 - c_rf).unsqueeze(-1)
        )  # [num_pairs, q_dim]

        # Scale with Coulomb constant in eV and Angstrom unit system!
        e_ij = _factor * e_ij  # [num_pairs, q_dim]

        # Weighted mean over charge channels
        e_ij_weighted = torch.sum(e_ij * qweights.unsqueeze(0), dim=-1) / torch.sum(
            qweights
        )  # [num_pairs]

        # Sum into nodes
        e_i = torch.zeros(x_mlp.size(0), device=x_mlp.device, dtype=x_mlp.dtype)
        e_i = e_i.index_add(0, i_idx, e_ij_weighted)
        e_i = e_i.index_add(0, j_idx, e_ij_weighted)

        x_out = x_mlp + e_i.unsqueeze(-1)  # [N, 1]

    else:
        raise ValueError(f"Unknown mode: {mode}")

    return x_out


class Model(nn.Module):
    r"""Normal scalar output plus a coulomb interaction using predicted charges.

    From: torchmdnet output modules, modified from aimnetcentral.
    It assumes the input features are shape [N, hidden_channels + q_channels]
    where q_channels are the predicted partial charges.
    """

    def __init__(
        self,
        hidden_channels: int,
        activation: str = "silu",
        allow_prior_model: bool = True,
        reduce_op: str = "sum",
        dtype: torch.dtype = torch.float,
        static_shapes: bool = False,
        cutoff = None,
        q_dim: int = 1,
        num_layers: int = 1,
        q_weights = None,
        coulomb_cutoff = None,
        **kwargs,
    ):
        super().__init__()
        self.static_shapes = static_shapes
        self.hidden_channels = hidden_channels
        self.q_dim = q_dim
        self.num_layers = num_layers
        self.cutoff = cutoff

        # Create MLP
        self.output_network = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2, dtype=dtype),
            nn.SiLU() if activation.lower() == "silu" else (nn.Mish() if activation.lower() == "mish" else getattr(nn, activation)()),
            nn.Linear(hidden_channels // 2, 1, dtype=dtype),
        )

        # Layer weights for Coulomb
        if q_weights is None:
            q_weights = [1.0] * (num_layers + 1)
        self.layer_weights = q_weights
        assert len(q_weights) == num_layers + 1

        _w = torch.zeros((num_layers + 1, q_dim), dtype=dtype)
        for i in range(num_layers + 1):
            _w[i, :] = torch.tensor(q_weights[i], dtype=dtype)
        _w = _w.flatten()
        self.register_buffer("qweights", _w)

        # Physical constants
        _Hartree = 27.211386024367243
        _half_Hartree = 0.5 * _Hartree
        _Bohr = 0.5291772105638411
        self._factor = _half_Hartree * _Bohr

        if self.cutoff is None:
            self.mode = "all_to_all"
            self.distance = None
        else:
            self.mode = "cutoff"
            # In full implementation, would use OptimizedDistance here
            self.distance = None
            self.epsilon_solvent = kwargs.get("coulomb_epsilon_solvent", 78.3)

        # For torchscript compatibility
        self.edge_index = torch.empty(2, 0)

        self.reset_parameters()

    def reset_parameters(self):
        for layer in self.output_network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                layer.bias.data.fill_(0)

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
        Pre-reduce step for scalar plus weighted Coulomb output.

        Args:
            x: Input features [N, hidden_channels + q_dim]
            v: Vector features (unused)
            z: Atomic numbers [N]
            pos: Positions [N, 3]
            batch: Batch indices [N]
            box: Box vectors (for PBC)

        Returns:
            x_out: Updated features with Coulomb contribution [N, 1]
        """
        if box is not None and self.mode == "all_to_all":
            raise ValueError("PBC is not supported with coulomb_cutoff = None")

        # Pass the trained output_network weights and the qweights buffer to the
        # functional core so the trained scalar-energy term is used (no random
        # weights) and the Coulomb contribution uses the learned charge weights.
        x_out = scalar_plus_weighted_coulomb_pre_reduce(
            x, v, z, pos, batch, box,
            hidden_channels=self.hidden_channels,
            q_dim=self.q_dim,
            qweights=self.qweights,
            mlp_weight1=self.output_network[0].weight,
            mlp_bias1=self.output_network[0].bias,
            mlp_weight2=self.output_network[2].weight,
            mlp_bias2=self.output_network[2].bias,
            coulomb_cutoff=self.cutoff,
            static_shapes=self.static_shapes,
            mode=self.mode,
            epsilon_solvent=getattr(self, "epsilon_solvent", 78.3),
        )

        return x_out

    def post_reduce(self, x: torch.Tensor) :
        """Post-reduce: no additional processing for this output model."""
        return x

    def forward(
        self,
        x: torch.Tensor,
        v,
        z: torch.Tensor,
        pos: torch.Tensor,
        batch: torch.Tensor,
        box = None,
    ) :
        x = self.pre_reduce(x, v, z, pos, batch, box)
        x = self.post_reduce(x)
        return x


# Hyperparameters & Data Generation
B = 64
H = 128
q_dim = 1

def get_inputs():
    torch.manual_seed(42)
    N = B
    x = torch.randn(N, H + q_dim)  # Include charge channels
    z = torch.randint(0, 10, (N,), dtype=torch.long)
    pos = torch.randn(N, 3)
    batch = torch.randint(0, 4, (N,), dtype=torch.long)
    return [x, None, z, pos, batch, None]

def get_init_inputs():
    return [H, "silu", True, "sum", torch.float, False, None, q_dim, 1, [1.0, 1.0], None]