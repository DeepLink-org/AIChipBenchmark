"""cutensornetExpectationComputeWithGradientsBackward

Implementation: https://docs.nvidia.com/cuda/cuquantum/latest/cutensornet/index.html
Profile source: https://github.com/NVIDIA/cuQuantum/blob/1140a19c6fbf899b8e5a93c4efdb900d64cf5836/python/samples/bindings/cutensornet/state/expectation_gradient_example.py
Computes the official four-qubit circuit expectation and reverse derivatives with respect to the two registered RY and RZ gate tensors.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-4qubit-pi4': {'qubits': 4, 'theta': 0.7853981633974483}}
DEFAULT_PROFILE = 'official-4qubit-pi4'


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
    half = torch.tensor(profile['theta'] / 2, dtype=torch.float64)
    c, s = half.cos().item(), half.sin().item()
    rx = h.new_tensor([[c, -1j*s], [-1j*s, c]])
    ry = h.new_tensor([[c, -s], [s, c]])
    rz = torch.diag(torch.exp(1j * h.new_tensor([-1, 1]) * half))
    x = h.new_tensor([[0, 1], [1, 0]])
    y = h.new_tensor([[0, -1j], [1j, 0]])
    z = h.new_tensor([[1, 0], [0, -1]])
    i = torch.eye(2, dtype=h.dtype)
    return [gates, ry, rz, rx, ((x, y, z, z), (i, z, z, i), (z, i, y, y)), torch.tensor([2, 3, 5], dtype=half.dtype)]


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


def value(gates, ry, rz, rx, operators, coefficients):
    h, cx = gates
    state = h.new_zeros((2, 2, 2, 2))
    state[0, 0, 0, 0] = 1
    for gate, wires in ((h, (1,)), (h, (3,)), (cx, (1, 2)), (cx, (2, 3)),
                        (ry, (0,)), (rx, (1,)), (rz, (2,)), (cx, (0, 1))):
        state = apply_gate(state, gate, wires)
    modes = ((0, 1, 2, 3),) * 3
    return expectation(state, operators, coefficients, modes)


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        gates, ry, rz, rx, operators, coefficients = inputs
        with torch.enable_grad():
            ry = ry.detach().requires_grad_(True)
            rz = rz.detach().requires_grad_(True)
            result = value(gates, ry, rz, rx, operators, coefficients)
            gradients = torch.autograd.grad(result, (ry, rz))
        return (result, *gradients)
