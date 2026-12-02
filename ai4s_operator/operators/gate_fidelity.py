"""gate_fidelity standalone KernelSwift-style benchmark.

PaddleQuantum definition abs(trace(U @ adjoint(V))) divided by gate dimension.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn


PROFILES = {'3-qubits': {'size': 8}, '5-qubits': {'size': 32}}
DEFAULT_PROFILE = '3-qubits'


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
    size = profile["size"]
    def make_unitary():
        sample = torch.randn(size, size, generator=generator, dtype=torch.complex64)
        return torch.linalg.qr(sample).Q
    return [make_unitary(), make_unitary()]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        u, v = inputs
        return torch.sum(u * v.conj()).abs() / u.shape[0]
