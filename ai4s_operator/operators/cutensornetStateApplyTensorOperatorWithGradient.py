"""cutensornetStateApplyTensorOperatorWithGradient

Source: https://docs.nvidia.com/cuda/cuquantum/latest/cutensornet/api/functions.html#cutensornetstateapplytensoroperatorwithgradient
Catalog ref: ai4s_ops.xlsx · AI4S 算子第 22 行 (cuTensorNet, L1)
Applies parameterized two-qubit tensor operators to a quantum tensor-network state and computes exact state amplitude & expectation scalar gradient w.r.t. the gate tensor.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {
    "qubits-6": {"qubits": 6},
    "qubits-10": {"qubits": 10},
}
DEFAULT_PROFILE = "qubits-6"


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
    re_s = torch.randn((2,) * n, generator=generator, dtype=torch.float64)
    im_s = torch.randn((2,) * n, generator=generator, dtype=torch.float64)
    state = torch.complex(re_s, im_s)
    state = state / state.norm()

    # Two-qubit tensor operator G (2, 2, 2, 2) and observable Z-like diagonal weights
    re_g = torch.randn(4, 4, generator=generator, dtype=torch.float64)
    im_g = torch.randn(4, 4, generator=generator, dtype=torch.float64)
    g_raw = torch.complex(re_g, im_g)
    q, _ = torch.linalg.qr(g_raw)
    gate = q.reshape(2, 2, 2, 2).contiguous()
    obs_diag = torch.randn((2,) * n, generator=generator, dtype=torch.float64)
    return [state, gate, obs_diag]


def _apply_two_qubit_gate(state: torch.Tensor, gate: torch.Tensor, wires: tuple[int, int]) -> torch.Tensor:
    untouched = tuple(i for i in range(state.ndim) if i not in wires)
    order = (*wires, *untouched)
    undo = tuple(order.index(i) for i in range(state.ndim))
    moved = state.permute(order).reshape(4, -1)
    updated = (gate.reshape(4, 4) @ moved).reshape((2,) * state.ndim)
    return updated.permute(undo).contiguous()


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        state, gate, obs_diag = inputs
        n = self.profile["qubits"]
        # Forward pass: apply two-qubit gate across adjacent pair (0, 1) and (n-2, n-1)
        psi1 = _apply_two_qubit_gate(state, gate, (0, 1))
        psi2 = _apply_two_qubit_gate(psi1, gate, (n - 2, n - 1))

        # Analytic adjoint gradient of L = <psi2 | diag(obs) | psi2> w.r.t. the second gate application
        cotangent = obs_diag.to(psi2.dtype) * psi2
        wires = (n - 2, n - 1)
        untouched = tuple(i for i in range(psi1.ndim) if i not in wires)
        order = (*wires, *untouched)
        a_mat = psi1.permute(order).reshape(4, -1)
        c_mat = cotangent.permute(order).reshape(4, -1)
        # dL/dG^* = 2 * C @ A^H reshaped to (2, 2, 2, 2)
        gate_grad = (2.0 * (c_mat @ a_mat.mH)).reshape(2, 2, 2, 2).contiguous()
        expectation = (psi2.conj() * cotangent).sum().real
        return expectation, gate_grad
