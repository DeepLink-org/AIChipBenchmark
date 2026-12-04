"""cutensornetStateApplyDiagonalTensorOperator

Implementation: https://docs.nvidia.com/cuda/cuquantum/26.06.0/cutensornet/api/functions.html#cutensornetstateapplydiagonaltensoroperator
Profile source: https://github.com/NVIDIA/cuQuantum/blob/1140a19c6fbf899b8e5a93c4efdb900d64cf5836/python/samples/bindings/cutensornet/state/expectation_example.py
Uses the two Z modes (1, 2) and the 16-qubit state of the official expectation example. The API diagonal specialization multiplies by their joint diagonal.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-16qubit': {'qubits': 16}}
DEFAULT_PROFILE = 'official-16qubit'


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
    h = torch.tensor([[1, 1], [1, -1]], dtype=torch.complex128) / 2 ** 0.5
    cx = torch.eye(4, dtype=torch.complex128)[[0, 1, 3, 2]]
    gates = (h, cx)
    return [h, cx, torch.tensor([1., -1., -1., 1.], dtype=torch.complex128)]


def apply_gate(state, gate, wires):
    untouched = tuple(i for i in range(state.ndim) if i not in wires)
    order = (*wires, *untouched)
    undo = tuple(order.index(i) for i in range(state.ndim))
    size = 2 ** len(wires)
    moved = state.permute(order).reshape(size, -1)
    return (gate.reshape(size, size) @ moved).reshape((2,) * state.ndim).permute(undo)


def circuit(gates, n):
    h, cx = gates
    state = h.new_zeros((2,) * n)
    state[(0,) * n] = 1
    state = apply_gate(state, h, (0,))
    for i in range(1, n):
        state = apply_gate(state, cx, (i - 1, i))
    return state


def marginal(state, modes):
    closed = tuple(i for i in range(state.ndim) if i not in modes)
    amplitudes = state.permute(*modes, *closed).reshape(2 ** len(modes), -1)
    return (amplitudes @ amplitudes.mH).reshape((2,) * (2 * len(modes)))


def expectation(state, operators, coefficients, modes):
    values = []
    for gates, wires in zip(operators, modes):
        updated = state
        for op, wire in zip(gates, wires):
            updated = apply_gate(updated, op, (wire,))
        values.append((state.conj() * updated).sum().real)
    return (torch.stack(values) * coefficients).sum()


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        h, cx, diagonal = inputs
        state = circuit((h, cx), self.profile['qubits'])
        shape = [1] * state.ndim
        shape[1] = shape[2] = 2
        return state * diagonal.reshape(shape)
