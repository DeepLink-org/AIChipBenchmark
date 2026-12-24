# Copyright (c) 2022 Institute for Quantum Computing, Baidu Inc. All Rights Reserved.
# Licensed under the Apache License, Version 2.0

"""solve_tsp

Source: https://github.com/PaddlePaddle/Quantum/blob/760c787f29e18db77ec6fba5e91da6166ae6599e/paddle_quantum/QAOA/tsp.py
Catalog ref: ai4s_ops.xlsx · AI4S 算子第 434 行 (PaddleQuantum, L3)
Differentiable QAOA alternating cost-Hamiltonian and RX mixer circuit & TSP Ising energy expectation evaluation.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {
    "cities-3-p2": {"cities": 3, "depth": 2},
    "cities-3-p4": {"cities": 3, "depth": 4},
}
DEFAULT_PROFILE = "cities-3-p2"


def get_profile(profile_name=None):
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[name])
    except KeyError:
        raise ValueError(f"unknown profile {name!r}; choose from {tuple(PROFILES)}") from None


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def _build_tsp_diagonal_hamiltonian(cities: int, dist_matrix: torch.Tensor, penalty: float = 4.0) -> torch.Tensor:
    """Exact diagonal Ising cost energy for all 2^(N^2) binary tour assignments x_{i,t}."""
    n_qubits = cities * cities
    dim = 1 << n_qubits
    basis = torch.arange(dim, dtype=torch.int64)
    # Extract binary grid x[state, city, time] in {0, 1}
    bits = []
    for q in range(n_qubits):
        bits.append(((basis >> (n_qubits - 1 - q)) & 1).to(torch.float64))
    x = torch.stack(bits, dim=-1).reshape(dim, cities, cities)

    # Constraint 1: each city visited once; Constraint 2: each time step has one city
    c_city = (x.sum(dim=2) - 1.0).square().sum(dim=1)
    c_time = (x.sum(dim=1) - 1.0).square().sum(dim=1)
    # Tour length cost sum_{i,j,t} D_{ij} x_{i,t} x_{j,(t+1)%N}
    x_next = torch.roll(x, shifts=-1, dims=2)
    tour = torch.einsum("ij,sit,sjt->s", dist_matrix, x, x_next)
    return tour + penalty * (c_city + c_time)


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    depth = profile["depth"]
    gamma = torch.rand(depth, generator=generator, dtype=torch.float64) * 0.5 + 0.1
    beta = torch.rand(depth, generator=generator, dtype=torch.float64) * 0.5 + 0.1
    return [gamma, beta]


def _apply_rx(state: torch.Tensor, angle: torch.Tensor, wire: int) -> torch.Tensor:
    c = torch.cos(angle)
    s = -torch.sin(angle)
    zero = torch.zeros_like(c)
    g00 = torch.complex(c, zero)
    g01 = torch.complex(zero, s)
    gate = torch.stack((torch.stack((g00, g01)), torch.stack((g01, g00))))
    moved = state.movedim(wire, -1)
    return (moved @ gate.transpose(-1, -2)).movedim(-1, wire).contiguous()


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        cities = int(self.profile["cities"])
        dist = torch.tensor([[0.0, 1.2, 2.3], [1.2, 0.0, 1.7], [2.3, 1.7, 0.0]], dtype=torch.float64)
        self.register_buffer("cost_diag", _build_tsp_diagonal_hamiltonian(cities, dist))

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        gamma, beta = inputs
        cities = int(self.profile["cities"])
        n_qubits = cities * cities
        dim = 1 << n_qubits
        rdtype = gamma.dtype
        cost = self.cost_diag.to(dtype=rdtype)

        # Initialize uniform superposition |+>^{\otimes n}
        amp = torch.full((dim,), dim ** -0.5, dtype=rdtype, device=gamma.device)
        psi = torch.complex(amp, torch.zeros_like(amp))

        for layer in range(gamma.shape[0]):
            # Cost unitary exp(-i * gamma_l * H_C)
            ang = -gamma[layer] * cost
            psi = psi * torch.complex(torch.cos(ang), torch.sin(ang))
            # Mixer unitary \prod_q Rx(2 * beta_l)
            psi_nd = psi.reshape((2,) * n_qubits)
            b_angle = beta[layer]
            for q in range(n_qubits):
                psi_nd = _apply_rx(psi_nd, b_angle, q)
            psi = psi_nd.flatten()

        probs = (psi.real * psi.real) + (psi.imag * psi.imag)
        return (probs * cost).sum()
