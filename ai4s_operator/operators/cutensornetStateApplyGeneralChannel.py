"""cutensornetStateApplyGeneralChannel standalone KernelSwift-style benchmark.

Evaluates a local amplitude-damping channel by summing its Kraus actions on a density matrix.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn


PROFILES = {'4-qubits': {'qubits': 4}, '7-qubits': {'qubits': 7}}
DEFAULT_PROFILE = '4-qubits'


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
    qubits = profile["qubits"]
    state = torch.randn(1 << qubits, dtype=torch.complex64, generator=generator)
    state = torch.nn.functional.normalize(state, dim=-1)
    return [state.outer(state.conj()), torch.tensor(0.17)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        density, strength = inputs
        tip = torch.eye(density.shape[0] // 2, dtype=density.dtype, device=density.device)
        first = torch.eye(2, dtype=density.dtype, device=density.device)
        first[1, 1] = (1 - strength).sqrt()
        second = torch.zeros_like(first)
        second[0, 1] = strength.sqrt()
        a, b = torch.kron(tip, first), torch.kron(tip, second)
        return a @ density @ a.mH + b @ density @ b.mH
