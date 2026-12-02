"""reflection_based_quantum_signal_processing standalone KernelSwift-style benchmark.

Calls the original PaddleQuantum NumPy QSP solver on Chebyshev input polynomials.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn
from numpy.polynomial import Chebyshev, Polynomial
from paddle_quantum.qsvt.qsp import reflection_based_quantum_signal_processing

PROFILES = {'degree-1': {'degree': 1}, 'degree-3': {'degree': 3}}
DEFAULT_PROFILE = 'degree-1'


def get_profile(profile_name=None):
    profile_name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[profile_name])
    except KeyError as exc:
        raise ValueError(f"unknown profile {profile_name!r}; choose from {tuple(PROFILES)}") from exc


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    degree = profile["degree"]
    polynomial = Chebyshev.basis(degree).convert(kind=Polynomial)
    return [torch.as_tensor(polynomial.coef, dtype=torch.float64)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        coefficients, = inputs
        polynomial = Polynomial(coefficients.detach().cpu().numpy())
        phase = reflection_based_quantum_signal_processing(polynomial)
        return torch.as_tensor(phase, dtype=torch.float64, device=coefficients.device)
