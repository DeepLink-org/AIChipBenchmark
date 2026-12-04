# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES
#
# SPDX-License-Identifier: BSD-3-Clause

"""cutensornetStateApplyUnitaryChannel

Implementation: https://docs.nvidia.com/cuda/cuquantum/26.06.0/cutensornet/api/functions.html#cutensornetstateapplyunitarychannel
Profile source: https://github.com/NVIDIA/cuQuantum/blob/1140a19c6fbf899b8e5a93c4efdb900d64cf5836/python/samples/tensornet/experimental/network_state/generic_states/example05_noisy_unitary_channels.py
cuQuantum's official six-qubit I/X bit-flip circuit, [0.95,0.05] probabilities, two gate layers and Pauli-weighted observable. Exact expectation sums all 64 branches instead of sampling trajectories. Fixtures use CPU Torch's seed 1, so the random unitary matrices have different values from CuPy but the same QR generation scheme.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-6qubit-bitflip': {'qubits': 6, 'probability': 0.05, 'seed': 1}}
DEFAULT_PROFILE = 'official-6qubit-bitflip'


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
    generator.manual_seed(profile['seed'])
    def make_gate(dimension):
        real = torch.rand(dimension, dimension, generator=generator)
        imag = torch.rand(dimension, dimension, generator=generator)
        q, _ = torch.linalg.qr(torch.complex(real, imag))
        return q.to(torch.complex128)
    return [make_gate(2), make_gate(4)]


def apply_gate(states, operator, modes, qubits):
    tensor = states.reshape(-1, *([2] * qubits))
    src = tuple(mode + 1 for mode in modes)
    dst = tuple(range(-len(modes), 0))
    ordered = tensor.movedim(src, dst)
    product = ordered.reshape(states.shape[0], -1, operator.size(0)) @ operator.T
    return product.reshape(ordered.shape).movedim(dst, src).reshape_as(states)


def observable(states, qubits):
    expectation = states.real.new_zeros(states.shape[0])
    for weight, gate in ((0.5, [[0, 1], [1, 0]]), (0.2, [[0, -1j], [1j, 0]]), (0.3, [[1, 0], [0, -1]])):
        transformed = states
        matrix = states.new_tensor(gate)
        for mode in (1, 3, 5):
            transformed = apply_gate(transformed, matrix, (mode,), qubits)
        expectation = expectation + weight * (states.conj() * transformed).sum(dim=-1).real
    return expectation


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        one_gate, two_gate = inputs
        qubits = self.profile['qubits']
        probability = self.profile['probability']
        zero = one_gate.new_zeros(2 ** qubits)
        zero[0] = 1
        flip = one_gate.new_tensor([[0, 1], [1, 0]])
        trajectories = zero.unsqueeze(0)
        probs = zero.real.new_ones(1)
        for mode in range(qubits):
            after_gate = apply_gate(trajectories, one_gate, (mode,), qubits)
            trajectories = torch.cat((after_gate, apply_gate(after_gate, flip, (mode,), qubits)))
            probs = torch.cat((probs * (1 - probability), probs * probability))
        for parity in range(2):
            for mode in range(parity, qubits - 1, 2):
                trajectories = apply_gate(trajectories, two_gate, (mode, mode + 1), qubits)
        return (probs * observable(trajectories, qubits)).sum()
