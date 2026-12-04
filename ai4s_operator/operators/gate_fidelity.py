"""gate_fidelity

Implementation: https://github.com/PaddlePaddle/Quantum/blob/760c787f29e18db77ec6fba5e91da6166ae6599e/paddle_quantum/qinfo.py#L160
Profile source: https://github.com/PaddlePaddle/Quantum/blob/760c787f29e18db77ec6fba5e91da6166ae6599e/paddle_quantum/gate/matrix.py
Computes the PaddleQuantum trace fidelity on official H/Z gates and official CNOT/SWAP gates.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-one-qubit': {'qubits': 1}, 'official-two-qubit': {'qubits': 2}}
DEFAULT_PROFILE = 'official-one-qubit'


def get_profile(profile_name=None):
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[name])
    except KeyError:
        raise ValueError(f"unknown profile {name!r}; choose from {tuple(PROFILES)}") from None


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    if profile['qubits'] == 1:
        return [torch.tensor([[1, 1], [1, -1]], dtype=torch.complex128) / 2 ** 0.5,
                torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)]
    return [torch.eye(4, dtype=torch.complex128)[[0, 1, 3, 2]], torch.eye(4, dtype=torch.complex128)[[0, 2, 1, 3]]]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        first, second = inputs
        return (first * second.conj()).sum().abs() / first.shape[0]
