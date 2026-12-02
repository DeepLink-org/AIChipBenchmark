"""VQESolver standalone KernelSwift-style benchmark.

Small transverse-field Hamiltonian VQE with a product-state ansatz, parameter-shift gradients, and fixed-step optimization.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'qubits-4': {'qubits': 4, 'steps': 8}, 'qubits-8': {'qubits': 8, 'steps': 16}}
DEFAULT_PROFILE = 'qubits-4'


def get_profile(profile_name=None):
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[name])
    except KeyError as error:
        raise ValueError(f"unknown profile {name!r}; choose from {tuple(PROFILES)}") from error


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    n = profile["qubits"]
    return [torch.randn(n, generator=generator) * 0.5,
            torch.rand(n-1, generator=generator) * 0.35 + 0.25,
            torch.rand(n, generator=generator) * 0.4 + 0.4]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        theta, coupling, field = inputs
        shifts = torch.eye(theta.numel(), dtype=theta.dtype, device=theta.device) * (torch.pi/2)
        def energy(angles):
            z = angles.cos()
            return -(coupling * z[..., 1:] * z[..., :-1]).sum(-1) - (field * angles.sin()).sum(-1)
        initial = energy(theta)
        for _ in range(self.profile["steps"]):
            gradient = (energy(theta + shifts) - energy(theta - shifts)) * 0.5
            theta = theta - 0.15 * gradient
        return initial, energy(theta), theta
