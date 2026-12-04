"""cutensornetStateApplyNetworkOperator

Implementation: https://docs.nvidia.com/cuda/cuquantum/26.06.0/cutensornet/api/functions.html#cutensornetstateapplynetworkoperator
Profile source: https://github.com/NVIDIA/cuQuantum/blob/1140a19c6fbf899b8e5a93c4efdb900d64cf5836/python/samples/bindings/cutensornet/state/mpo_mps_sampling_example.py
Applies the official five alternating four-site open-boundary MPO layers to a six-qubit vacuum. Returns the state before the sampling example’s subsequent MPS compression.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-6qubit-mpo': {'qubits': 6, 'sites': 4, 'bond': 2, 'layers': 5}}
DEFAULT_PROFILE = 'official-6qubit-mpo'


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
    d, bond = 2, profile['bond']
    shapes = ((d, bond, d), (bond, d, bond, d), (bond, d, bond, d), (bond, d, d))
    return [torch.complex(torch.rand(shape, dtype=torch.float64, generator=generator),
                          torch.rand(shape, dtype=torch.float64, generator=generator)) for shape in shapes]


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
        a, b, c, d = inputs
        mpo = torch.einsum('iaj,akbl,bmcn,cop->ikmojlnp', a, b, c, d)
        n = self.profile['qubits']
        state = a.new_zeros((2,) * n)
        state[(0,) * n] = 1
        for layer in range(self.profile['layers']):
            start = 2 * (layer % 2)
            state = apply_gate(state, mpo, tuple(range(start, start + 4)))
        return state
