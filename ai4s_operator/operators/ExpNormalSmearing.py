"""
ExpNormalSmearing - Exponential normal smearing for radial basis functions.

From: [github](https://github.com/torchmd/torchmd-net) torchmdnet/models/utils.py:ExpNormalSmearing

Core operation:
  1. Compute cosine cutoff on distances
  2. Apply exponential transformation: exp(alpha * (-dist + cutoff_lower))
  3. Subtract means and apply Gaussian: exp(-beta * (transformed - means)^2)
  4. Multiply by cutoff

Notes:
  - Uses the PhysNet parameterization for means and betas
  - Means range from exp(-cutoff_upper + cutoff_lower) to 1
  - Betas are computed to provide uniform coverage
  - All parameters are learned buffers (or fixed)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    r"""Exponential normal smearing for radial basis functions.

    From: PhysNet: A Neural Network for Predicting Energies, Forces, Dipole Moments, and Partial Charges;
    O. Unke and M. Meuwly. J. Chem. Theory Comput. (2019).
    """

    def __init__(
        self,
        cutoff_lower: float = 0.0,
        cutoff_upper: float = 5.0,
        num_rbf: int = 50,
        trainable: bool = True,
        dtype: torch.dtype = torch.float32,
    ):
        super(Model, self).__init__()
        self.cutoff_lower = cutoff_lower
        self.cutoff_upper = cutoff_upper
        self.num_rbf = num_rbf
        self.trainable = trainable
        self.dtype = dtype
        self.cutoff_fn = CosineCutoff(0, cutoff_upper)
        self.alpha = 5.0 / (cutoff_upper - cutoff_lower)

        means, betas = self._initial_params()
        if trainable:
            self.register_parameter("means", nn.Parameter(means))
            self.register_parameter("betas", nn.Parameter(betas))
        else:
            self.register_buffer("means", means)
            self.register_buffer("betas", betas)

        self.reset_parameters()

    def _initial_params(self):
        """Initialize means and betas according to PhysNet parameters."""
        start_value = torch.exp(
            torch.scalar_tensor(
                -self.cutoff_upper + self.cutoff_lower, dtype=self.dtype
            )
        )
        means = torch.linspace(start_value, 1, self.num_rbf, dtype=self.dtype)
        betas = torch.tensor(
            [(2 / self.num_rbf * (1 - start_value)) ** -2] * self.num_rbf,
            dtype=self.dtype,
        )
        return means, betas

    def reset_parameters(self):
        means, betas = self._initial_params()
        self.means.data.copy_(means)
        self.betas.data.copy_(betas)

    def forward(self, dist: torch.Tensor) :
        """
        Args:
            dist: Distance values [N] or [N, 1]

        Returns:
            RBF features [N, num_rbf]
        """
        dist = dist.unsqueeze(-1)
        cutoff = self.cutoff_fn(dist)
        transformed = torch.exp(self.alpha * (-dist + self.cutoff_lower)) - self.means
        rbf = cutoff * torch.exp(-self.betas * transformed**2)
        return rbf


def CosineCutoff(cutoff_lower: float = 0.0, cutoff_upper: float = 5.0) -> nn.Module:
    """Create a cosine cutoff module."""
    return CosineCutoffModule(cutoff_lower, cutoff_upper)


class CosineCutoffModule(nn.Module):
    """Cosine cutoff module."""

    def __init__(self, cutoff_lower: float = 0.0, cutoff_upper: float = 5.0):
        super(CosineCutoffModule, self).__init__()
        self.cutoff_lower = cutoff_lower
        self.cutoff_upper = cutoff_upper

    def forward(self, distances: torch.Tensor) :
        if self.cutoff_lower > 0:
            cutoffs = 0.5 * (
                torch.cos(
                    torch.pi * (
                        2 * (distances - self.cutoff_lower) / (self.cutoff_upper - self.cutoff_lower) + 1.0
                    )
                )
                + 1.0
            )
            cutoffs = cutoffs * (distances < self.cutoff_upper)
            cutoffs = cutoffs * (distances > self.cutoff_lower)
            return cutoffs
        else:
            cutoffs = 0.5 * (torch.cos(distances * torch.pi / self.cutoff_upper) + 1.0)
            cutoffs = cutoffs * (distances < self.cutoff_upper)
            return cutoffs


# Functional version for standalone use
def exp_normal_smearing_forward(
    dist: torch.Tensor,
    means: torch.Tensor,
    betas: torch.Tensor,
    cutoff_lower: float = 0.0,
    cutoff_upper: float = 5.0,
    alpha = None,
    trainable: bool = True,
) :
    """
    Functional core of ExpNormalSmearing.

    Args:
        dist: Distance values [N] or [N, 1]
        means: RBF means [num_rbf]
        betas: RBF betas [num_rbf]
        cutoff_lower/cutoff_upper: Distance bounds
        alpha: Smearing parameter (default: 5.0 / (cutoff_upper - cutoff_lower))
        trainable: Whether parameters are trainable

    Returns:
        RBF features [N, num_rbf]
    """
    if alpha is None:
        alpha = 5.0 / (cutoff_upper - cutoff_lower)

    dist = dist.unsqueeze(-1)
    
    # Cosine cutoff
    if cutoff_lower > 0:
        cutoffs = 0.5 * (
            torch.cos(
                torch.pi * (
                    2 * (dist - cutoff_lower) / (cutoff_upper - cutoff_lower) + 1.0
                )
            )
            + 1.0
        )
        cutoffs = cutoffs * (dist < cutoff_upper)
        cutoffs = cutoffs * (dist > cutoff_lower)
    else:
        cutoffs = 0.5 * (torch.cos(dist * torch.pi / cutoff_upper) + 1.0)
        cutoffs = cutoffs * (dist < cutoff_upper)
    
    # Exponential transformation
    transformed = torch.exp(alpha * (-dist + cutoff_lower)) - means
    rbf = cutoffs * torch.exp(-betas * transformed**2)
    
    return rbf


# Hyperparameters & Data Generation
B = 64
num_rbf = 50

def get_inputs():
    torch.manual_seed(42)
    N = B
    dist = torch.rand(N) * 4.0 + 0.5  # distances in [0.5, 4.5]
    return [dist]

def get_init_inputs():
    return [0.0, 5.0, num_rbf, True, torch.float32]