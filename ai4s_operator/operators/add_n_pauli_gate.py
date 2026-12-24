# Copyright (c) 2022 Institute for Quantum Computing, Baidu Inc. All Rights Reserved.
# Licensed under the Apache License, Version 2.0

"""add_n_pauli_gate

Source: https://github.com/PaddlePaddle/Quantum/blob/760c787f29e18db77ec6fba5e91da6166ae6599e/paddle_quantum/trotter.py
Catalog ref: ai4s_ops.xlsx · AI4S 算子第 366 行 (PaddleQuantum, L1)
Trotter-Suzuki multi-qubit Pauli-string time-evolution gate exp(-i * theta / 2 * (P_0 x ... x P_{n-1})) in pure PyTorch.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {
    "qubits-6-pauli": {"qubits": 6, "pauli": "XYZXZY"},
    "qubits-10-pauli": {"qubits": 10, "pauli": "XYZXZYIXYZ"},
}
DEFAULT_PROFILE = "qubits-6-pauli"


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
    n = profile["qubits"]
    dim = 1 << n
    re = torch.randn(dim, generator=generator, dtype=torch.float64)
    im = torch.randn(dim, generator=generator, dtype=torch.float64)
    state = torch.complex(re, im)
    state = state / state.norm()
    theta = torch.tensor(0.73, dtype=torch.float64)
    return [state, theta]


def _apply_1q(state: torch.Tensor, gate: torch.Tensor, wire: int) -> torch.Tensor:
    moved = state.movedim(wire, -1)
    out = moved @ gate.transpose(-1, -2)
    return out.movedim(-1, wire).contiguous()


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        n = int(self.profile["qubits"])
        pauli = self.profile["pauli"]
        active = [i for i, ch in enumerate(pauli) if ch != "I"]
        # Precompute parity of active qubits for every computational basis state |z>
        basis = torch.arange(1 << n, dtype=torch.int64)
        parity = torch.zeros_like(basis)
        for q in active:
            shift = n - 1 - q
            parity = parity ^ ((basis >> shift) & 1)
        # +1 for even parity, -1 for odd parity
        signs = (1 - 2 * parity).to(torch.float64)
        self.register_buffer("signs", signs)
        inv_sqrt2 = 2.0 ** -0.5
        self.register_buffer(
            "h_gate",
            torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.complex128) * inv_sqrt2,
        )
        self.register_buffer(
            "rx_pos",
            torch.tensor([[1.0, -1.0j], [-1.0j, 1.0]], dtype=torch.complex128) * inv_sqrt2,
        )
        self.register_buffer(
            "rx_neg",
            torch.tensor([[1.0, 1.0j], [1.0j, 1.0]], dtype=torch.complex128) * inv_sqrt2,
        )

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        state, theta = inputs
        n = int(self.profile["qubits"])
        pauli = self.profile["pauli"]
        cdtype = state.dtype
        rdtype = theta.dtype

        h_gate = self.h_gate.to(dtype=cdtype)
        rx_pos = self.rx_pos.to(dtype=cdtype)
        rx_neg = self.rx_neg.to(dtype=cdtype)

        psi = state.reshape((2,) * n)
        # 1. Rotate each active wire into Z basis
        for q, ch in enumerate(pauli):
            if ch == "X":
                psi = _apply_1q(psi, h_gate, q)
            elif ch == "Y":
                psi = _apply_1q(psi, rx_pos, q)

        # 2. Apply diagonal parity phase exp(-i * (theta/2) * sign(z)) equivalent to CNOT ladder + Rz + CNOT^-1
        phase_angle = -0.5 * theta * self.signs.to(dtype=rdtype)
        phase = torch.complex(torch.cos(phase_angle), torch.sin(phase_angle))
        psi = (psi.flatten() * phase).reshape((2,) * n)

        # 3. Rotate active wires back from Z basis
        for q, ch in enumerate(pauli):
            if ch == "X":
                psi = _apply_1q(psi, h_gate, q)
            elif ch == "Y":
                psi = _apply_1q(psi, rx_neg, q)

        return psi.flatten()
